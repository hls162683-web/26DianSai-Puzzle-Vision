"""Validate pixel-to-A4 calibration against independent measured points."""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

from piece_vision.calibration_io import load_coordinate_calibration
from piece_vision.coordinate_mapper import CoordinateMapper
from piece_vision.coordinate_types import CoordinateCalibration

from .manual_points import collect_points


FRAME_ID = "a4_landscape_top_left_mm"
IMAGE_SIZE_PX = (640, 480)
MIN_VALIDATION_POINTS = 5
MAX_MEAN_ERROR_MM = 1.0
MAX_SINGLE_ERROR_MM = 2.0

PointCollector = Callable[..., np.ndarray | None]


def _readonly_array(value: object, shape_tail: tuple[int, ...]) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("invalid_validation_points") from error
    if (
        array.ndim != len(shape_tail) + 1
        or array.shape[1:] != shape_tail
        or len(array) < MIN_VALIDATION_POINTS
        or not np.isfinite(array).all()
    ):
        raise ValueError("invalid_validation_points")
    result = array.copy()
    result.flags.writeable = False
    return result


def _readonly_distances(value: object, count: int) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("invalid_validation_points") from error
    if (
        array.shape != (count,)
        or not np.isfinite(array).all()
        or np.any(array < 0)
    ):
        raise ValueError("invalid_validation_points")
    result = array.copy()
    result.flags.writeable = False
    return result


@dataclass(frozen=True)
class MappingValidationReport:
    """Measured millimeter errors for independent A4 interior points."""

    expected_points_mm: np.ndarray
    mapped_points_mm: np.ndarray
    errors_xy_mm: np.ndarray
    distance_errors_mm: np.ndarray
    mean_distance_error_mm: float
    max_distance_error_mm: float
    passed: bool

    def __post_init__(self) -> None:
        expected = _readonly_array(self.expected_points_mm, (2,))
        mapped = _readonly_array(self.mapped_points_mm, (2,))
        errors = _readonly_array(self.errors_xy_mm, (2,))
        if mapped.shape != expected.shape or errors.shape != expected.shape:
            raise ValueError("invalid_validation_points")
        distances = _readonly_distances(
            self.distance_errors_mm,
            len(expected),
        )
        object.__setattr__(self, "expected_points_mm", expected)
        object.__setattr__(self, "mapped_points_mm", mapped)
        object.__setattr__(self, "errors_xy_mm", errors)
        object.__setattr__(self, "distance_errors_mm", distances)


def _validation_pair(
    raw_points_px: object,
    expected_points_mm: object,
) -> tuple[np.ndarray, np.ndarray]:
    raw = _readonly_array(raw_points_px, (2,))
    expected = _readonly_array(expected_points_mm, (2,))
    if raw.shape != expected.shape:
        raise ValueError("invalid_validation_points")
    return raw, expected


def evaluate_mapping(
    raw_points_px: np.ndarray,
    expected_points_mm: np.ndarray,
    *,
    calibration: CoordinateCalibration,
) -> MappingValidationReport:
    """Map measured clicks and compute signed plus Euclidean errors."""

    raw, expected = _validation_pair(raw_points_px, expected_points_mm)
    mapped = CoordinateMapper().map_points(raw, calibration=calibration)
    if mapped.shape != expected.shape or not np.isfinite(mapped).all():
        raise ValueError("point_mapping_failed")
    errors = mapped - expected
    distances = np.linalg.norm(errors, axis=1)
    mean_error = float(np.mean(distances))
    max_error = float(np.max(distances))
    return MappingValidationReport(
        expected_points_mm=expected,
        mapped_points_mm=mapped,
        errors_xy_mm=errors,
        distance_errors_mm=distances,
        mean_distance_error_mm=mean_error,
        max_distance_error_mm=max_error,
        passed=(
            mean_error <= MAX_MEAN_ERROR_MM
            and max_error <= MAX_SINGLE_ERROR_MM
        ),
    )


def _load_known_points(path: Path) -> np.ndarray:
    try:
        with path.open("r", encoding="utf-8") as stream:
            payload = json.load(stream)
    except FileNotFoundError as error:
        raise ValueError(f"{path}: file_not_found") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: invalid_json") from error
    except OSError as error:
        raise ValueError(f"{path}: read_failed") from error
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: invalid_root")
    if payload.get("frame_id") != FRAME_ID:
        raise ValueError(f"{path}: invalid_frame_id")
    if "points_mm" not in payload:
        raise ValueError(f"{path}: missing_points_mm")
    try:
        return _readonly_array(payload["points_mm"], (2,))
    except ValueError as error:
        raise ValueError(f"{path}: invalid_validation_points") from error


def _report_payload(report: MappingValidationReport) -> dict:
    return {
        "schema_version": 1,
        "frame_id": FRAME_ID,
        "expected_points_mm": report.expected_points_mm.tolist(),
        "mapped_points_mm": report.mapped_points_mm.tolist(),
        "errors_xy_mm": report.errors_xy_mm.tolist(),
        "distance_errors_mm": report.distance_errors_mm.tolist(),
        "mean_distance_error_mm": report.mean_distance_error_mm,
        "max_distance_error_mm": report.max_distance_error_mm,
        "passed": report.passed,
        "acceptance": {
            "max_mean_distance_error_mm": MAX_MEAN_ERROR_MM,
            "max_single_distance_error_mm": MAX_SINGLE_ERROR_MM,
        },
    }


def _save_report(path: Path, report: MappingValidationReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("w", encoding="utf-8") as stream:
            json.dump(
                _report_payload(report),
                stream,
                ensure_ascii=False,
                indent=2,
            )
            stream.write("\n")
    except OSError as error:
        raise ValueError(f"{path}: write_failed") from error


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate highest-pose A4 mapping with measured interior points."
    )
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--intrinsics", required=True, type=Path)
    parser.add_argument("--plane-mapping", required=True, type=Path)
    parser.add_argument("--known-points", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    point_collector: PointCollector = collect_points,
) -> int:
    """Collect validation clicks, save the report, and return acceptance status."""

    args = _build_parser().parse_args(argv)
    try:
        calibration = load_coordinate_calibration(
            args.intrinsics,
            args.plane_mapping,
        )
        expected_points = _load_known_points(args.known_points)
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

    labels = tuple(f"P{index + 1}" for index in range(len(expected_points)))
    raw_points = point_collector(
        image,
        labels=labels,
        window_name="A4 mapping validation points",
    )
    if raw_points is None:
        print("validation point collection cancelled", file=sys.stderr)
        return 3
    try:
        report = evaluate_mapping(
            raw_points,
            expected_points,
            calibration=calibration,
        )
        _save_report(args.output, report)
    except ValueError as error:
        print(str(error), file=sys.stderr)
        return 2

    for index, (expected, mapped, error_xy, distance) in enumerate(
        zip(
            report.expected_points_mm,
            report.mapped_points_mm,
            report.errors_xy_mm,
            report.distance_errors_mm,
        ),
        start=1,
    ):
        print(
            f"P{index}: expected={expected.tolist()} "
            f"mapped={mapped.tolist()} "
            f"error={error_xy.tolist()} distance={distance:.6f} mm"
        )
    print(f"mean distance error: {report.mean_distance_error_mm:.6f} mm")
    print(f"max distance error: {report.max_distance_error_mm:.6f} mm")
    print(f"passed: {report.passed}")
    print(f"saved: {args.output}")
    return 0 if report.passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
