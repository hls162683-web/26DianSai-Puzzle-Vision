#!/usr/bin/env python3
"""Solve the known four-piece puzzle in one legacy still image."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Optional, Sequence

import cv2
import numpy as np

from piece_vision.config import DetectionParams, PolygonParams
from piece_vision.coordinate_mapper import CoordinateMapper
from piece_vision.detector import PieceDetector
from piece_vision.fixed_puzzle_solver import FixedPuzzleSolver
from piece_vision.fixed_templates import fixed_e_problem_templates
from piece_vision.fixed_visualizer import draw_fixed_solution
from piece_vision.metric_types import (
    FixedPuzzleResult,
    TargetPlacement,
    TemplateMatchParams,
)
from piece_vision.runtime.offline_case import (
    OfflineCaseLoader,
    RUNTIME_IMAGE_SIZE_PX,
)
from piece_vision.visualizer import draw_detection


_TARGET = TargetPlacement(
    origin_xy_mm=(252.75, 55.0),
    rotation_deg=90.0,
)
_MATCH_PARAMS = TemplateMatchParams(max_fit_rms_mm=2.5)


def _write_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"failed to write image: {path}")


def solve_fixed_still_image(
    image_path: str | Path,
    corners_path: str | Path,
    output_dir: str | Path,
) -> dict[str, object]:
    """Run detector, metric mapping, and fixed-template planning once."""

    image_path = Path(image_path)
    corners_path = Path(corners_path)
    output_dir = Path(output_dir)
    case = OfflineCaseLoader().load(image_path, corners_path)
    native_size = case.native_image_size_px
    frame = case.source.latest().frame
    calibration = case.calibration
    resized_corners = case.runtime_corners_px
    detection_params = DetectionParams(
        polygon=PolygonParams(epsilon_ratio=0.0125),
    )
    detection = PieceDetector().detect(
        frame,
        params=detection_params,
        debug=True,
    )

    mapping = CoordinateMapper().map_pieces(
        detection.pieces,
        image_size_px=RUNTIME_IMAGE_SIZE_PX,
        calibration=calibration,
    )
    observations = mapping.observations if mapping.success else []
    if mapping.success:
        started = time.perf_counter()
        solution = FixedPuzzleSolver().solve(
            observations,
            templates=fixed_e_problem_templates(),
            target=_TARGET,
            params=_MATCH_PARAMS,
        )
        elapsed_solver_ms = (time.perf_counter() - started) * 1000.0
    else:
        solution = FixedPuzzleResult(
            success=False,
            plans=[],
            failure_reason=mapping.failure_reason or "mapping_failed",
        )
        elapsed_solver_ms = 0.0

    payload: dict[str, object] = {
        "mode": "fixed_0x01",
        "image_path": str(image_path),
        "native_image_size_px": list(native_size),
        "runtime_image_size_px": list(RUNTIME_IMAGE_SIZE_PX),
        "corner_fixture": {
            "image_size_px": list(case.native_image_size_px),
            "corners_px_tl_tr_br_bl": case.native_corners_px.tolist(),
            "resized_corners_px_tl_tr_br_bl": resized_corners.tolist(),
        },
        "detection_params": asdict(detection_params),
        "match_params": asdict(_MATCH_PARAMS),
        "target": asdict(_TARGET),
        "target_size_mm": [100.0, 60.0],
        "detected_count": len(detection.pieces),
        "vertex_counts_px": [
            len(piece.vertices_px) for piece in detection.pieces
        ],
        "success": solution.success,
        "failure_reason": solution.failure_reason,
        "elapsed_solver_ms": elapsed_solver_ms,
        "plans": [asdict(plan) for plan in solution.plans],
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    _write_image(
        output_dir / f"{stem}_fixed_detected.jpg",
        draw_detection(frame, detection),
    )
    _write_image(
        output_dir / f"{stem}_fixed_solution.png",
        draw_fixed_solution(
            observations,
            solution,
            fixed_e_problem_templates(),
            _TARGET,
        ),
    )
    try:
        with (output_dir / f"{stem}_fixed_result.json").open(
            "w",
            encoding="utf-8",
        ) as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    except OSError as error:
        raise OSError("failed to write result JSON") from error
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Solve the known four-piece puzzle in one still image."
    )
    parser.add_argument("input_image", type=Path)
    parser.add_argument(
        "--a4-corners",
        type=Path,
        default=Path("tests/fixtures/real_a4_corners.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/fixed_solver"),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = solve_fixed_still_image(
            args.input_image,
            args.a4_corners,
            args.output_dir,
        )
    except (OSError, ValueError) as error:
        print(f"demo_fixed_solve: {error}", file=sys.stderr)
        return 2

    plans = result["plans"]
    max_rms = (
        max(plan["fit_rms_mm"] for plan in plans)
        if isinstance(plans, list) and plans
        else None
    )
    print(
        f"input={args.input_image} detected={result['detected_count']} "
        f"success={result['success']} max_rms_mm={max_rms} "
        f"solver_ms={result['elapsed_solver_ms']:.2f}"
    )
    return 0 if result["success"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
