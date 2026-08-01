"""Typed loading of the complete Raspberry Pi runtime configuration."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from piece_vision.config import (
    ContourFilterParams,
    DetectionParams,
    MaskParams,
    PolygonParams,
)
from piece_vision.fixed_templates import fixed_e_problem_templates
from piece_vision.geometric_solver import (
    GeometricSolverParams,
    GeometricTarget,
    TargetAxis,
)
from piece_vision.metric_types import (
    FixedTemplatePoseCorrection,
    TargetPlacement,
    TemplateMatchParams,
)
from piece_vision.poker_types import (
    PokerSolverParams,
    PokerTarget,
    TargetAxis as PokerTargetAxis,
)
from piece_vision.runtime.board_frame import MotionFrame
from piece_vision.runtime.camera_stream import CameraSettings
from piece_vision.runtime.serial_transport import SerialSettings


@dataclass(frozen=True)
class WebSettings:
    host: str = "0.0.0.0"
    port: int = 5000
    jpeg_quality: int = 60
    publish_interval_s: float = 0.03

    def __post_init__(self) -> None:
        if not isinstance(self.host, str) or not self.host:
            raise ValueError("host_must_be_nonempty")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("port_must_be_in_range")
        if (
            type(self.jpeg_quality) is not int
            or not 1 <= self.jpeg_quality <= 100
        ):
            raise ValueError("jpeg_quality_must_be_in_range")
        interval = float(self.publish_interval_s)
        if not math.isfinite(interval) or interval <= 0:
            raise ValueError("publish_interval_s_must_be_positive")
        object.__setattr__(self, "publish_interval_s", interval)


@dataclass(frozen=True)
class RuntimeSettings:
    camera: CameraSettings
    serial: SerialSettings
    web: WebSettings
    motion_frame: MotionFrame
    intrinsics_path: Path
    plane_mapping_path: Path
    detection_params: DetectionParams
    target: TargetPlacement
    match_params: TemplateMatchParams
    geometric_target: GeometricTarget
    geometric_params: GeometricSolverParams
    poker_target: PokerTarget
    poker_params: PokerSolverParams
    fixed_template_pose_corrections: tuple[
        FixedTemplatePoseCorrection, ...
    ] = ()


def _mapping(value: object, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{field}_must_be_object")
    return value


def _require(mapping: dict[str, Any], key: str, field: str) -> Any:
    if key not in mapping:
        raise ValueError(f"missing_{field}.{key}")
    return mapping[key]


def _group(root: dict[str, Any], name: str) -> dict[str, Any]:
    return _mapping(_require(root, name, "root"), name)


def _reject_unknown_keys(
    mapping: dict[str, Any],
    *,
    allowed: set[str],
    field: str,
) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ValueError(f"unsupported_{field}.{unknown[0]}")


def _build(group_name: str, constructor, **kwargs):
    try:
        return constructor(**kwargs)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{group_name}: {error}") from error


def _validate_target_inside_a4(target: TargetPlacement) -> None:
    theta = np.deg2rad(target.rotation_deg)
    rotation = np.array(
        [
            [np.cos(theta), -np.sin(theta)],
            [np.sin(theta), np.cos(theta)],
        ],
        dtype=np.float64,
    )
    origin = np.asarray(target.origin_xy_mm, dtype=np.float64)
    for template in fixed_e_problem_templates():
        points = (rotation @ template.vertices_local_mm.T).T + origin
        if (
            np.any(points[:, 0] < 0.0)
            or np.any(points[:, 0] > 297.0)
            or np.any(points[:, 1] < 0.0)
            or np.any(points[:, 1] > 210.0)
        ):
            raise ValueError("fixed_puzzle: target_outside_a4")


def load_runtime_settings(path: str | Path) -> RuntimeSettings:
    config_path = Path(path)
    try:
        with config_path.open("r", encoding="utf-8") as stream:
            root = json.load(stream)
    except FileNotFoundError as error:
        raise ValueError(f"{config_path}: file_not_found") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"{config_path}: invalid_json") from error
    except OSError as error:
        raise ValueError(f"{config_path}: read_failed") from error
    root = _mapping(root, "root")

    camera_data = _group(root, "camera")
    camera = _build(
        "camera",
        CameraSettings,
        device_index=_require(camera_data, "device_index", "camera"),
        width=_require(camera_data, "width", "camera"),
        height=_require(camera_data, "height", "camera"),
        requested_fps=_require(
            camera_data,
            "requested_fps",
            "camera",
        ),
        buffer_size=_require(camera_data, "buffer_size", "camera"),
        fourcc=_require(camera_data, "fourcc", "camera"),
    )
    if (camera.width, camera.height) != (640, 480):
        raise ValueError("camera: runtime_requires_640x480")

    serial_data = _group(root, "serial")
    serial_settings = _build(
        "serial",
        SerialSettings,
        port=_require(serial_data, "port", "serial"),
        baudrate=_require(serial_data, "baudrate", "serial"),
        read_timeout_s=_require(
            serial_data,
            "read_timeout_s",
            "serial",
        ),
        write_timeout_s=_require(
            serial_data,
            "write_timeout_s",
            "serial",
        ),
        reconnect_delay_s=_require(
            serial_data,
            "reconnect_delay_s",
            "serial",
        ),
    )

    web_data = _group(root, "web")
    web = _build(
        "web",
        WebSettings,
        host=_require(web_data, "host", "web"),
        port=_require(web_data, "port", "web"),
        jpeg_quality=_require(web_data, "jpeg_quality", "web"),
        publish_interval_s=_require(
            web_data,
            "publish_interval_s",
            "web",
        ),
    )

    calibration_data = _group(root, "calibration")
    intrinsics_value = _require(
        calibration_data,
        "intrinsics_path",
        "calibration",
    )
    plane_value = _require(
        calibration_data,
        "plane_mapping_path",
        "calibration",
    )
    if not isinstance(intrinsics_value, str) or not intrinsics_value:
        raise ValueError("calibration.intrinsics_path_must_be_nonempty")
    if not isinstance(plane_value, str) or not plane_value:
        raise ValueError("calibration.plane_mapping_path_must_be_nonempty")
    base = config_path.resolve().parent
    intrinsics_path = (base / intrinsics_value).resolve()
    plane_mapping_path = (base / plane_value).resolve()

    frame_data = _group(root, "control_frame")
    motion_frame = _build(
        "control_frame",
        MotionFrame,
        yellow_origin_x_a4_mm=_require(
            frame_data,
            "yellow_origin_x_a4_mm",
            "control_frame",
        ),
        magnet_home_yellow_mm=_require(
            frame_data,
            "magnet_home_yellow_mm",
            "control_frame",
        ),
        magnet_motion_correction_yellow_mm=frame_data.get(
            "magnet_motion_correction_yellow_mm",
            (0.0, 0.0),
        ),
    )

    detection_data = _group(root, "detection")
    mask = _build(
        "detection",
        MaskParams,
        saturation_max=_require(
            detection_data,
            "saturation_max",
            "detection",
        ),
        value_min=_require(detection_data, "value_min", "detection"),
        morph_kernel_size=_require(
            detection_data,
            "morph_kernel_size",
            "detection",
        ),
        morph_open_iterations=_require(
            detection_data,
            "morph_open_iterations",
            "detection",
        ),
    )
    contour = _build(
        "detection",
        ContourFilterParams,
        min_area_ratio=_require(
            detection_data,
            "min_area_ratio",
            "detection",
        ),
        max_area_ratio=_require(
            detection_data,
            "max_area_ratio",
            "detection",
        ),
        border_margin_px=_require(
            detection_data,
            "border_margin_px",
            "detection",
        ),
    )
    polygon = _build(
        "detection",
        PolygonParams,
        epsilon_ratio=_require(
            detection_data,
            "epsilon_ratio",
            "detection",
        ),
        epsilon_min=_require(
            detection_data,
            "epsilon_min",
            "detection",
        ),
        epsilon_max=_require(
            detection_data,
            "epsilon_max",
            "detection",
        ),
        epsilon_step=_require(
            detection_data,
            "epsilon_step",
            "detection",
        ),
        min_vertices=_require(
            detection_data,
            "min_vertices",
            "detection",
        ),
        max_vertices=_require(
            detection_data,
            "max_vertices",
            "detection",
        ),
    )
    detection_params = DetectionParams(
        mask=mask,
        contour=contour,
        polygon=polygon,
    )

    fixed_data = _group(root, "fixed_puzzle")
    _reject_unknown_keys(
        fixed_data,
        allowed={"target_origin_xy_mm", "target_rotation_deg"},
        field="fixed_puzzle",
    )
    target = _build(
        "fixed_puzzle",
        TargetPlacement,
        origin_xy_mm=_require(
            fixed_data,
            "target_origin_xy_mm",
            "fixed_puzzle",
        ),
        rotation_deg=_require(
            fixed_data,
            "target_rotation_deg",
            "fixed_puzzle",
        ),
    )
    match_params = TemplateMatchParams()
    fixed_template_pose_corrections: tuple[
        FixedTemplatePoseCorrection, ...
    ] = ()
    _validate_target_inside_a4(target)

    geometric_data = _group(root, "geometric_puzzle")
    _reject_unknown_keys(
        geometric_data,
        allowed={
            "target_center_xy_mm",
            "long_axis",
            "placement_clearance_mm",
            "max_solver_time_ms",
            "target_long_side_range_mm",
            "target_short_side_range_mm",
            "max_frame_area_error_ratio",
        },
        field="geometric_puzzle",
    )
    try:
        long_axis = TargetAxis(
            _require(
                geometric_data,
                "long_axis",
                "geometric_puzzle",
            )
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"geometric_puzzle: {error}") from error
    geometric_target = _build(
        "geometric_puzzle",
        GeometricTarget,
        center_xy_mm=_require(
            geometric_data,
            "target_center_xy_mm",
            "geometric_puzzle",
        ),
        long_axis=long_axis,
    )
    geometric_params = _build(
        "geometric_puzzle",
        GeometricSolverParams,
        placement_clearance_mm=_require(
            geometric_data,
            "placement_clearance_mm",
            "geometric_puzzle",
        ),
        max_solver_time_ms=_require(
            geometric_data,
            "max_solver_time_ms",
            "geometric_puzzle",
        ),
        target_long_side_range_mm=geometric_data.get(
            "target_long_side_range_mm",
            (90.0, 125.0),
        ),
        target_short_side_range_mm=geometric_data.get(
            "target_short_side_range_mm",
            (50.0, 95.0),
        ),
        max_frame_area_error_ratio=geometric_data.get(
            "max_frame_area_error_ratio",
            0.08,
        ),
    )

    poker_data = _group(root, "unknown_poker")
    _reject_unknown_keys(
        poker_data,
        allowed={
            "target_center_xy_mm",
            "long_axis",
            "placement_clearance_mm",
            "max_solver_time_ms",
            "texture_weight",
            "corner_similarity_threshold",
            "corner_uniqueness_margin",
            "edge_length_tolerance",
            "texture_samples",
            "texture_strip_px",
        },
        field="unknown_poker",
    )
    try:
        poker_long_axis = PokerTargetAxis(
            _require(poker_data, "long_axis", "unknown_poker")
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"unknown_poker: {error}") from error
    poker_target = _build(
        "unknown_poker",
        PokerTarget,
        center_xy_mm=_require(
            poker_data,
            "target_center_xy_mm",
            "unknown_poker",
        ),
        long_axis=poker_long_axis,
    )
    poker_params = _build(
        "unknown_poker",
        PokerSolverParams,
        placement_clearance_mm=_require(
            poker_data,
            "placement_clearance_mm",
            "unknown_poker",
        ),
        max_solver_time_ms=_require(
            poker_data,
            "max_solver_time_ms",
            "unknown_poker",
        ),
        texture_weight=poker_data.get("texture_weight", 0.20),
        corner_similarity_threshold=poker_data.get(
            "corner_similarity_threshold", 0.80
        ),
        corner_uniqueness_margin=poker_data.get(
            "corner_uniqueness_margin", 0.08
        ),
        edge_length_tolerance=poker_data.get(
            "edge_length_tolerance", 0.22
        ),
        texture_samples=poker_data.get("texture_samples", 48),
        texture_strip_px=poker_data.get("texture_strip_px", 5),
    )

    return RuntimeSettings(
        camera=camera,
        serial=serial_settings,
        web=web,
        motion_frame=motion_frame,
        intrinsics_path=intrinsics_path,
        plane_mapping_path=plane_mapping_path,
        detection_params=detection_params,
        target=target,
        match_params=match_params,
        fixed_template_pose_corrections=fixed_template_pose_corrections,
        poker_target=poker_target,
        poker_params=poker_params,
        geometric_target=geometric_target,
        geometric_params=geometric_params,
    )
