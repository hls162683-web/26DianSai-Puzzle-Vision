#!/usr/bin/env python3
"""Capture the live camera view and explain a Mode-2 planning attempt."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from dataclasses import asdict, is_dataclass
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from piece_vision.calibration_io import load_coordinate_calibration
from piece_vision.coordinate_mapper import CoordinateMapper
from piece_vision.detector import PieceDetector
from piece_vision.fixed_puzzle_solver import FixedPuzzleSolver
from piece_vision.geometric_solver import GeometricPuzzleSolver
from piece_vision.runtime.board_registration import AutomaticA4Registrar
from piece_vision.runtime.planner_router import (
    PlannerRouter,
    _build_divider_reject_mask,
    _build_piece_search_mask,
)
from piece_vision.runtime.protocol import PuzzleMode
from piece_vision.runtime.runtime_config import load_runtime_settings


def _json_safe(value):
    if is_dataclass(value):
        return _json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _capture_mjpeg_frame(url: str, *, timeout_s: float) -> np.ndarray:
    with urllib.request.urlopen(url, timeout=timeout_s) as response:
        data = bytearray()
        while True:
            chunk = response.read(4096)
            if not chunk:
                break
            data.extend(chunk)
            start = data.find(b"\xff\xd8")
            end = data.find(b"\xff\xd9", start + 2)
            if start >= 0 and end >= 0:
                encoded = np.frombuffer(data[start : end + 2], dtype=np.uint8)
                frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                if frame is None:
                    break
                if frame.shape[:2] != (480, 640):
                    frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
                return frame
    raise RuntimeError("live_frame_capture_failed")


def _build_planner(settings, calibration):
    return PlannerRouter(
        detector=PieceDetector(),
        mapper=CoordinateMapper(),
        fixed_solver=FixedPuzzleSolver(),
        geometric_solver=GeometricPuzzleSolver(),
        detection_params=settings.detection_params,
        calibration=calibration,
        fixed_target=settings.target,
        fixed_match_params=settings.match_params,
        geometric_target=settings.geometric_target,
        geometric_params=settings.geometric_params,
        registrar=AutomaticA4Registrar(),
        yellow_origin_x_a4_mm=settings.motion_frame.yellow_origin_x_a4_mm,
    )


def _explain_detection(frame: np.ndarray, settings, calibration) -> dict[str, object]:
    registrar = AutomaticA4Registrar()
    registration = registrar.register(frame, calibration.intrinsics)
    explanation: dict[str, object] = {
        "registration_success": registration.success,
        "registration_diagnostics": registration.diagnostics,
    }
    if not registration.success or registration.calibration is None:
        return explanation

    active_calibration = registration.calibration
    region_mask = (
        registration.left_region_mask
        if registration.left_region_mask is not None
        else _build_piece_search_mask(frame.shape[:2], active_calibration)
    )
    boundary_reject_mask = _build_divider_reject_mask(
        frame.shape[:2],
        active_calibration,
    )
    detection = PieceDetector().detect(
        frame,
        params=settings.detection_params,
        region_mask=region_mask,
        boundary_reject_mask=boundary_reject_mask,
        print_material_recovery=False,
        debug=True,
    )
    explanation["detected_piece_count"] = len(detection.pieces)
    explanation["detected_pieces"] = [
        {
            "id": piece.instance_id,
            "area_px2": piece.area_px2,
            "centroid_px": piece.centroid_px,
            "vertices_px": piece.vertices_px.tolist(),
        }
        for piece in detection.pieces
    ]

    mapping = CoordinateMapper().map_pieces(
        detection.pieces,
        image_size_px=(frame.shape[1], frame.shape[0]),
        calibration=active_calibration,
    )
    explanation["mapping_success"] = mapping.success
    explanation["mapping_failure_reason"] = mapping.failure_reason
    if mapping.success:
        explanation["observations"] = [
            {
                "id": observation.instance_id,
                "centroid_mm": observation.centroid_mm,
                "vertices_mm": observation.vertices_mm.tolist(),
            }
            for observation in mapping.observations
        ]
    return explanation


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Capture live camera and explain Mode-2 planning."
    )
    parser.add_argument(
        "--stream-url",
        default="http://127.0.0.1:5000/stream/live.mjpg",
    )
    parser.add_argument("--config", default="config/runtime_v1.json")
    parser.add_argument("--output-dir", default="artifacts/mode2_live_debug")
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = _capture_mjpeg_frame(args.stream_url, timeout_s=8.0)
    cv2.imwrite(str(output_dir / "live_frame.jpg"), frame)

    settings = load_runtime_settings(args.config)
    calibration = load_coordinate_calibration(
        settings.intrinsics_path,
        settings.plane_mapping_path,
    )
    planner = _build_planner(settings, calibration)
    result = planner.plan(PuzzleMode.UNKNOWN_WHITE, frame)
    if result.annotated_frame is not None:
        cv2.imwrite(str(output_dir / "detection.jpg"), result.annotated_frame)
    if result.solution_frame is not None:
        cv2.imwrite(str(output_dir / "solution.jpg"), result.solution_frame)

    payload = {
        "success": result.success,
        "failure_reason": result.failure_reason,
        "plan_count": len(result.plans),
        "registration_diagnostics": result.registration_diagnostics,
        "solver_diagnostics": result.solver_diagnostics,
        "explanation": _explain_detection(frame, settings, calibration),
    }
    (output_dir / "mode2_debug.json").write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(_json_safe(payload), ensure_ascii=False, indent=2))
    return 0 if result.success else 3


if __name__ == "__main__":
    raise SystemExit(main())
