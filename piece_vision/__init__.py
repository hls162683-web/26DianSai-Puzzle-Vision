"""Pixel-space puzzle-piece detection primitives."""

from .config import (
    ContourFilterParams,
    DetectionParams,
    MaskParams,
    PolygonParams,
)
from .calibration_io import load_coordinate_calibration
from .coordinate_mapper import CoordinateMapper
from .coordinate_types import (
    A4PlaneMapping,
    CameraIntrinsics,
    CoordinateCalibration,
    CoordinateMappingResult,
)
from .detector import PieceDetector
from .exporter import detection_result_to_dict, save_detection_json
from .fixed_puzzle_solver import FixedPuzzleSolver
from .fixed_templates import fixed_e_problem_templates
from .metric_types import (
    FixedPuzzleResult,
    MetricPieceObservation,
    PiecePlacementPlan,
    PieceTemplate,
    TargetPlacement,
    TemplateMatch,
    TemplateMatchingResult,
    TemplateMatchParams,
)
from .template_matcher import FixedTemplateMatcher
from .types import (
    CandidateDebug,
    DetectionDebugData,
    DetectionResult,
    PieceObservation,
    RejectReason,
)
from .visualizer import draw_candidate_debug, draw_detection

__all__ = [
    "A4PlaneMapping",
    "CameraIntrinsics",
    "CandidateDebug",
    "ContourFilterParams",
    "CoordinateCalibration",
    "CoordinateMapper",
    "CoordinateMappingResult",
    "DetectionDebugData",
    "DetectionParams",
    "DetectionResult",
    "detection_result_to_dict",
    "draw_candidate_debug",
    "draw_detection",
    "FixedPuzzleResult",
    "FixedPuzzleSolver",
    "FixedTemplateMatcher",
    "fixed_e_problem_templates",
    "MaskParams",
    "MetricPieceObservation",
    "PiecePlacementPlan",
    "PieceDetector",
    "PieceObservation",
    "PieceTemplate",
    "PolygonParams",
    "RejectReason",
    "load_coordinate_calibration",
    "save_detection_json",
    "TargetPlacement",
    "TemplateMatch",
    "TemplateMatchingResult",
    "TemplateMatchParams",
]
