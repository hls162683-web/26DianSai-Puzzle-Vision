#!/usr/bin/env python3
"""Capture the live camera view and explain a Mode-3 planning attempt."""

from __future__ import annotations

import argparse
import json
import sys
import time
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
from piece_vision.poker_corner_matcher import detect_rank_corner_pairs
from piece_vision.poker_edge_matcher import length_based_matches
from piece_vision.poker_feature_extractor import extract_poker_pieces_with_pixel_data
from piece_vision.poker_layout_search import (
    rectangle_quality,
    solve_layout_exhaustive,
    total_overlap_area,
)
from piece_vision.poker_puzzle_solver import (
    PokerPuzzleSolver,
    _normalize_angle_deg,
    _rank_anchor_pose,
    _rank_corner_pair_pose_ok,
    _select_card_orientation,
    _transform_points,
)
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
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            chunk = response.read(4096)
            if not chunk:
                break
            data.extend(chunk)
            start = data.find(b"\xff\xd8")
            end = data.find(b"\xff\xd9", start + 2)
            if start >= 0 and end >= 0:
                encoded = np.frombuffer(data[start : end + 2], dtype=np.uint8)
                frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                if frame is not None:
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
        poker_solver=PokerPuzzleSolver(),
        detection_params=settings.detection_params,
        calibration=calibration,
        fixed_target=settings.target,
        fixed_match_params=settings.match_params,
        geometric_target=settings.geometric_target,
        geometric_params=settings.geometric_params,
        poker_target=settings.poker_target,
        poker_params=settings.poker_params,
        registrar=AutomaticA4Registrar(),
        yellow_origin_x_a4_mm=settings.motion_frame.yellow_origin_x_a4_mm,
    )


def _mode3_explanation(frame: np.ndarray, settings, calibration) -> dict[str, object]:
    registrar = AutomaticA4Registrar()
    registration = registrar.register(frame, calibration.intrinsics)
    explanation: dict[str, object] = {
        "registration_success": registration.success,
        "registration_diagnostics": registration.diagnostics,
    }
    if not registration.success or registration.calibration is None:
        return explanation

    active_calibration = registration.calibration
    detector = PieceDetector()
    mapper = CoordinateMapper()
    region_mask = registration.left_region_mask
    if region_mask is None:
        region_mask = _build_piece_search_mask(frame.shape[:2], active_calibration)
    boundary_reject_mask = _build_divider_reject_mask(
        frame.shape[:2], active_calibration
    )
    detection = detector.detect(
        frame,
        params=settings.detection_params,
        region_mask=region_mask,
        boundary_reject_mask=boundary_reject_mask,
        debug=True,
    )
    explanation["detected_piece_count"] = len(detection.pieces)
    explanation["detected_vertices_px"] = [
        piece.vertices_px.tolist() for piece in detection.pieces
    ]
    mapping = mapper.map_pieces(
        detection.pieces,
        image_size_px=(frame.shape[1], frame.shape[0]),
        calibration=active_calibration,
    )
    explanation["mapping_success"] = mapping.success
    explanation["mapping_failure_reason"] = mapping.failure_reason
    if not mapping.success:
        return explanation

    height, width = frame.shape[:2]
    contours_px = [piece.contour for piece in detection.pieces]
    vertices_px = [piece.vertices_px for piece in detection.pieces]
    masks_px = []
    for contour in contours_px:
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2.drawContours(mask, [contour], -1, 255, cv2.FILLED)
        masks_px.append(mask)

    poker_pieces = extract_poker_pieces_with_pixel_data(
        frame,
        mapping.observations,
        contours_px,
        masks_px,
        settings.poker_params,
        piece_vertices_px=vertices_px,
    )
    explanation["poker_piece_count"] = len(poker_pieces)
    explanation["poker_vertex_counts"] = [len(piece.vertices_mm) for piece in poker_pieces]

    corner_pairs = detect_rank_corner_pairs(
        frame, poker_pieces, settings.poker_params, max_pairs=20
    )
    explanation["corner_pair_count"] = len(corner_pairs)
    explanation["corner_pairs"] = [
        {
            "similarity": float(first.pair_similarity),
            "first": {"piece": first.piece_id, "vertex": first.vertex_index},
            "second": {"piece": second.piece_id, "vertex": second.vertex_index},
        }
        for first, second in corner_pairs
    ]

    edge_matches = length_based_matches(poker_pieces, settings.poker_params)
    explanation["edge_match_count"] = len(edge_matches)
    layout = {}
    if corner_pairs and edge_matches:
        first_pair = corner_pairs[0]
        layout = solve_layout_exhaustive(
            poker_pieces,
            edge_matches,
            settings.poker_params,
            corner_code_ids={first_pair[0].piece_id, first_pair[1].piece_id},
        )
        explanation["layout_strategy"] = "top_corner_constrained"
    if not layout and edge_matches:
        layout = solve_layout_exhaustive(
            poker_pieces,
            edge_matches,
            settings.poker_params,
        )
        explanation["layout_strategy"] = "unconstrained"
    explanation["layout_found"] = bool(layout)
    if not layout:
        return explanation

    explanation["layout_rectangle_quality"] = rectangle_quality(layout)
    explanation["layout_overlap_area_mm2"] = total_overlap_area(layout)
    explanation["layout_centers_mm"] = {
        str(piece_id): layout[piece_id].center_mm.tolist() for piece_id in layout
    }
    explanation["pair_pose_ok"] = [
        bool(_rank_corner_pair_pose_ok(poker_pieces, layout, pair))
        for pair in corner_pairs
    ]
    explanation["pair_pose_details"] = [
        _pair_pose_details(poker_pieces, layout, pair) for pair in corner_pairs
    ]
    explanation["orientation_with_all_pairs"] = (
        _select_card_orientation(layout, poker_pieces, corner_pairs=corner_pairs)
        is not None
    )
    return explanation


def _pair_pose_details(poker_pieces, layout, pair) -> dict[str, object]:
    by_id = {piece.instance_id: piece for piece in poker_pieces}
    points = np.vstack([pose.polygon_mm for pose in layout.values()])
    min_x, min_y = points.min(axis=0)
    max_x, max_y = points.max(axis=0)
    destinations = {
        "tl": np.array([min_x, min_y], dtype=np.float32),
        "br": np.array([max_x, max_y], dtype=np.float32),
    }
    details = []
    assigned = {}
    for candidate in pair:
        piece = by_id[candidate.piece_id]
        pose = layout[candidate.piece_id]
        source_corner = piece.vertices_mm[candidate.vertex_index].reshape(1, 2)
        mapped = _transform_points(source_corner, pose.matrix)[0]
        side = min(
            destinations,
            key=lambda name: float(np.linalg.norm(mapped - destinations[name])),
        )
        expected = _rank_anchor_pose(
            piece,
            candidate,
            destinations[side],
            bottom_right=side == "br",
        )
        assigned[side] = assigned.get(side, 0) + 1
        details.append(
            {
                "piece": candidate.piece_id,
                "vertex": candidate.vertex_index,
                "mapped_corner_mm": mapped.tolist(),
                "nearest_side": side,
                "distance_to_side_mm": float(np.linalg.norm(mapped - destinations[side])),
                "pose_theta_delta_deg": float(pose.theta_delta_deg),
                "expected_theta_delta_deg": float(expected.theta_delta_deg),
                "theta_error_deg": abs(
                    _normalize_angle_deg(
                        pose.theta_delta_deg - expected.theta_delta_deg
                    )
                ),
            }
        )
    return {"assigned_side_counts": assigned, "candidates": details}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Capture live camera and explain Mode-3 planning."
    )
    parser.add_argument(
        "--stream-url",
        default="http://127.0.0.1:5000/stream/live.mjpg",
    )
    parser.add_argument("--config", default="config/runtime_v1.json")
    parser.add_argument("--output-dir", default="artifacts/mode3_live_debug")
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
    result = planner.plan(PuzzleMode.UNKNOWN_POKER, frame)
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
        "explanation": _mode3_explanation(frame, settings, calibration),
    }
    (output_dir / "mode3_debug.json").write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(_json_safe(payload), ensure_ascii=False, indent=2))
    return 0 if result.success else 3


if __name__ == "__main__":
    raise SystemExit(main())
