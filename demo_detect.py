#!/usr/bin/env python3
"""Run PieceDetector on one image and save transparent debug artifacts."""

import argparse
from pathlib import Path
import sys
from typing import Optional, Sequence

import cv2

from piece_vision.config import (
    ContourFilterParams,
    DetectionParams,
    MaskParams,
    PolygonParams,
)
from piece_vision.detector import PieceDetector
from piece_vision.exporter import save_detection_json
from piece_vision.visualizer import draw_candidate_debug, draw_detection


def build_parser() -> argparse.ArgumentParser:
    defaults = DetectionParams()
    parser = argparse.ArgumentParser(
        description="Detect white puzzle pieces and save debug artifacts."
    )
    parser.add_argument("input_image", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--expected-count", type=int, default=4)

    parser.add_argument(
        "--white-s-max",
        type=int,
        default=defaults.mask.saturation_max,
    )
    parser.add_argument(
        "--white-v-min",
        type=int,
        default=defaults.mask.value_min,
    )
    parser.add_argument(
        "--morph-kernel-size",
        type=int,
        default=defaults.mask.morph_kernel_size,
    )
    parser.add_argument(
        "--morph-open-iterations",
        type=int,
        default=defaults.mask.morph_open_iterations,
    )
    parser.add_argument(
        "--min-area-ratio",
        type=float,
        default=defaults.contour.min_area_ratio,
    )
    parser.add_argument(
        "--max-area-ratio",
        type=float,
        default=defaults.contour.max_area_ratio,
    )
    parser.add_argument(
        "--border-margin-px",
        type=int,
        default=defaults.contour.border_margin_px,
    )
    parser.add_argument(
        "--polygon-epsilon",
        type=float,
        default=defaults.polygon.epsilon_ratio,
    )
    parser.add_argument(
        "--polygon-epsilon-min",
        type=float,
        default=defaults.polygon.epsilon_min,
    )
    parser.add_argument(
        "--polygon-epsilon-max",
        type=float,
        default=defaults.polygon.epsilon_max,
    )
    parser.add_argument(
        "--polygon-epsilon-step",
        type=float,
        default=defaults.polygon.epsilon_step,
    )
    parser.add_argument(
        "--min-vertices",
        type=int,
        default=defaults.polygon.min_vertices,
    )
    parser.add_argument(
        "--max-vertices",
        type=int,
        default=defaults.polygon.max_vertices,
    )
    return parser


def _params_from_args(args: argparse.Namespace) -> DetectionParams:
    return DetectionParams(
        mask=MaskParams(
            saturation_max=args.white_s_max,
            value_min=args.white_v_min,
            morph_kernel_size=args.morph_kernel_size,
            morph_open_iterations=args.morph_open_iterations,
        ),
        contour=ContourFilterParams(
            min_area_ratio=args.min_area_ratio,
            max_area_ratio=args.max_area_ratio,
            border_margin_px=args.border_margin_px,
        ),
        polygon=PolygonParams(
            epsilon_ratio=args.polygon_epsilon,
            epsilon_min=args.polygon_epsilon_min,
            epsilon_max=args.polygon_epsilon_max,
            epsilon_step=args.polygon_epsilon_step,
            min_vertices=args.min_vertices,
            max_vertices=args.max_vertices,
        ),
    )


def _write_image(path: Path, image) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"failed to write image: {path}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    frame = cv2.imread(str(args.input_image))
    if frame is None:
        print(
            f"demo_detect: cannot read input image: {args.input_image}",
            file=sys.stderr,
        )
        return 2

    try:
        params = _params_from_args(args)
        result = PieceDetector().detect(frame, params=params, debug=True)
        if result.debug is None:
            raise RuntimeError("debug result unexpectedly missing")

        output_dir: Path = args.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = args.input_image.stem
        _write_image(
            output_dir / f"{stem}_mask_raw.png",
            result.debug.raw_white_mask,
        )
        _write_image(
            output_dir / f"{stem}_mask_clean.png",
            result.debug.cleaned_white_mask,
        )
        _write_image(
            output_dir / f"{stem}_candidates.jpg",
            draw_candidate_debug(frame, result),
        )
        _write_image(
            output_dir / f"{stem}_annotated.jpg",
            draw_detection(frame, result),
        )
        save_detection_json(
            output_dir / f"{stem}_result.json",
            frame.shape,
            result,
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"demo_detect: {error}", file=sys.stderr)
        return 1

    print(
        f"input={args.input_image} pieces={len(result.pieces)} "
        f"expected={args.expected_count} output={args.output_dir}"
    )
    if len(result.pieces) != args.expected_count:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
