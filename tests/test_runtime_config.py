import json
from dataclasses import asdict
from pathlib import Path

import pytest

from piece_vision.geometric_solver import TargetAxis
from piece_vision.runtime.runtime_config import load_runtime_settings


def runtime_payload():
    return {
        "camera": {
            "device_index": 0,
            "width": 640,
            "height": 480,
            "requested_fps": 60,
            "buffer_size": 1,
            "fourcc": "MJPG",
        },
        "serial": {
            "port": "/dev/ttyAMA10",
            "baudrate": 115200,
            "read_timeout_s": 0.01,
            "write_timeout_s": 0.0,
            "reconnect_delay_s": 0.5,
        },
        "web": {
            "host": "0.0.0.0",
            "port": 5000,
            "jpeg_quality": 60,
            "publish_interval_s": 0.03,
        },
        "calibration": {
            "intrinsics_path": "../calibration/configs/camera_intrinsics.yaml",
            "plane_mapping_path": "../calibration/configs/a4_highest_center.yaml",
        },
        "control_frame": {
            "yellow_origin_x_a4_mm": 148.5,
            "magnet_home_yellow_mm": [0.0, 150.0],
        },
        "fixed_puzzle": {
            "target_origin_xy_mm": [252.75, 55.0],
            "target_rotation_deg": 90.0,
        },
        "geometric_puzzle": {
            "target_center_xy_mm": [222.75, 105.0],
            "long_axis": "y",
            "placement_clearance_mm": 3.0,
            "max_solver_time_ms": 5000,
        },
        "unknown_poker": {
            "target_center_xy_mm": [222.75, 105.0],
            "long_axis": "y",
            "placement_clearance_mm": 3.0,
            "max_solver_time_ms": 8000,
            "texture_weight": 0.20,
            "corner_similarity_threshold": 0.80,
            "corner_uniqueness_margin": 0.08,
            "edge_length_tolerance": 0.22,
            "texture_samples": 48,
            "texture_strip_px": 5,
        },
        "detection": {
            "saturation_max": 100,
            "value_min": 150,
            "morph_kernel_size": 3,
            "morph_open_iterations": 1,
            "min_area_ratio": 0.005,
            "max_area_ratio": 0.1,
            "border_margin_px": 2,
            "epsilon_ratio": 0.0125,
            "epsilon_min": 0.0025,
            "epsilon_max": 0.04,
            "epsilon_step": 0.005,
            "min_vertices": 3,
            "max_vertices": 5,
        },
    }


def write_runtime_json(tmp_path, payload=None):
    path = tmp_path / "config" / "runtime.json"
    path.parent.mkdir()
    path.write_text(
        json.dumps(payload or runtime_payload()),
        encoding="utf-8",
    )
    return path


def test_load_runtime_defaults_match_real_b5_contract(tmp_path):
    path = write_runtime_json(tmp_path)
    settings = load_runtime_settings(path)

    assert settings.camera.width == 640
    assert settings.camera.requested_fps == 60
    assert settings.serial.port == "/dev/ttyAMA10"
    assert settings.web.port == 5000
    assert settings.motion_frame.yellow_origin_x_a4_mm == 148.5
    assert settings.motion_frame.magnet_home_yellow_mm == (0.0, 150.0)
    assert settings.motion_frame.magnet_motion_correction_yellow_mm == (
        0.0,
        0.0,
    )
    assert settings.target.origin_xy_mm == (252.75, 55.0)
    assert settings.target.rotation_deg == 90.0
    assert settings.geometric_target.center_xy_mm == (222.75, 105.0)
    assert settings.geometric_target.long_axis is TargetAxis.Y
    assert asdict(settings.geometric_params) == {
        "placement_clearance_mm": 3.0,
        "max_solver_time_ms": 5000,
            "target_long_side_range_mm": (90.0, 125.0),
            "target_short_side_range_mm": (50.0, 95.0),
            "max_frame_area_error_ratio": 0.08,
    }


def test_every_detector_threshold_is_explicitly_loaded(tmp_path):
    settings = load_runtime_settings(write_runtime_json(tmp_path))

    assert asdict(settings.detection_params) == {
        "mask": {
            "saturation_max": 100,
            "value_min": 150,
            "morph_kernel_size": 3,
            "morph_open_iterations": 1,
        },
        "contour": {
            "min_area_ratio": 0.005,
            "max_area_ratio": 0.1,
            "border_margin_px": 2,
        },
        "polygon": {
            "epsilon_ratio": 0.0125,
            "epsilon_min": 0.0025,
            "epsilon_max": 0.04,
            "epsilon_step": 0.005,
            "min_vertices": 3,
            "max_vertices": 5,
        },
    }


def test_calibration_paths_resolve_relative_to_config_file(tmp_path):
    path = write_runtime_json(tmp_path)

    settings = load_runtime_settings(path)

    assert settings.intrinsics_path == (
        tmp_path / "calibration/configs/camera_intrinsics.yaml"
    ).resolve()
    assert settings.plane_mapping_path == (
        tmp_path / "calibration/configs/a4_highest_center.yaml"
    ).resolve()


def test_missing_nested_key_names_the_complete_field(tmp_path):
    payload = runtime_payload()
    del payload["detection"]["epsilon_step"]

    with pytest.raises(ValueError, match="detection.epsilon_step"):
        load_runtime_settings(write_runtime_json(tmp_path, payload))


@pytest.mark.parametrize(
    "field",
    [
        "target_center_xy_mm",
        "long_axis",
        "placement_clearance_mm",
        "max_solver_time_ms",
    ],
)
def test_missing_geometric_key_names_complete_field(tmp_path, field):
    payload = runtime_payload()
    del payload["geometric_puzzle"][field]

    with pytest.raises(ValueError, match=f"geometric_puzzle.{field}"):
        load_runtime_settings(write_runtime_json(tmp_path, payload))


def test_optional_geometric_size_ranges_are_loaded(tmp_path):
    payload = runtime_payload()
    payload["geometric_puzzle"]["target_long_side_range_mm"] = [95.0, 130.0]
    payload["geometric_puzzle"]["target_short_side_range_mm"] = [45.0, 98.0]
    payload["geometric_puzzle"]["max_frame_area_error_ratio"] = 0.10

    settings = load_runtime_settings(write_runtime_json(tmp_path, payload))

    assert settings.geometric_params.target_long_side_range_mm == (
        95.0,
        130.0,
    )
    assert settings.geometric_params.target_short_side_range_mm == (
        45.0,
        98.0,
    )
    assert settings.geometric_params.max_frame_area_error_ratio == 0.10


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("long_axis", "x"),
        ("placement_clearance_mm", 6.0),
        ("max_solver_time_ms", 0),
    ],
)
def test_invalid_geometric_configuration_is_rejected(tmp_path, field, value):
    payload = runtime_payload()
    payload["geometric_puzzle"][field] = value

    with pytest.raises(ValueError, match="geometric_puzzle"):
        load_runtime_settings(write_runtime_json(tmp_path, payload))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("target_origin_xy_mm", [250.0, 180.0]),
        ("target_rotation_deg", float("nan")),
    ],
)
def test_invalid_fixed_target_configuration_is_rejected(tmp_path, field, value):
    payload = runtime_payload()
    payload["fixed_puzzle"][field] = value

    with pytest.raises(ValueError, match="fixed_puzzle"):
        load_runtime_settings(write_runtime_json(tmp_path, payload))


def test_repository_runtime_json_loads_with_expected_paths():
    path = Path("config/runtime_v1.json")

    settings = load_runtime_settings(path)

    assert settings.intrinsics_path == Path(
        "calibration/configs/camera_intrinsics.yaml"
    ).resolve()
    assert settings.plane_mapping_path == Path(
        "calibration/configs/a4_plane_mapping.yaml"
    ).resolve()
    assert settings.detection_params.contour.min_area_ratio == pytest.approx(
        0.0035
    )
    assert settings.motion_frame.magnet_home_yellow_mm == (12.0, 80.0)
    assert settings.motion_frame.magnet_motion_correction_yellow_mm == (
        -2.0,
        -1.3,
    )
    assert asdict(settings.geometric_params) == {
        "placement_clearance_mm": 5.0,
        "max_solver_time_ms": 5000,
            "target_long_side_range_mm": (90.0, 125.0),
            "target_short_side_range_mm": (50.0, 95.0),
            "max_frame_area_error_ratio": 0.08,
    }
    assert settings.target.origin_xy_mm == (252.75, 55.0)
    assert settings.target.rotation_deg == 90.0
    assert settings.geometric_target.center_xy_mm == (222.75, 105.0)


@pytest.mark.parametrize(
    ("group", "field", "value"),
    [
        ("fixed_puzzle", "max_fit_rms_mm", 3.0),
        ("geometric_puzzle", "edge_length_abs_tolerance_mm", 4.0),
        ("geometric_puzzle", "beam_width", 24),
        ("geometric_puzzle", "min_rectangle_fill_ratio", 0.9),
    ],
)
def test_removed_solver_tuning_keys_are_rejected(
    tmp_path,
    group,
    field,
    value,
):
    payload = runtime_payload()
    payload[group][field] = value

    with pytest.raises(ValueError, match=field):
        load_runtime_settings(write_runtime_json(tmp_path, payload))
