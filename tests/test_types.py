import numpy as np

from piece_vision.config import DetectionParams
from piece_vision.types import (
    CandidateDebug,
    DetectionDebugData,
    DetectionResult,
    PieceObservation,
    RejectReason,
)


def test_detection_result_keeps_effective_params_without_debug_payload():
    params = DetectionParams()

    result = DetectionResult(pieces=[], params=params, debug=None)

    assert result.params is params
    assert result.pieces == []
    assert result.debug is None


def test_candidate_debug_exposes_rejection_reasons():
    contour = np.array([[[0, 0]], [[2, 0]], [[1, 1]]], dtype=np.int32)
    candidate = CandidateDebug(
        candidate_id=1,
        contour=contour,
        approximated_vertices=None,
        area_px2=1.0,
        area_ratio=0.001,
        bounding_rect=(0, 0, 3, 2),
        epsilon_ratio_used=None,
        reject_reasons=(RejectReason.AREA_TOO_SMALL,),
        accepted=False,
    )

    assert candidate.reject_reasons[0].value == "area_too_small"
    assert not candidate.accepted


def test_debug_data_and_piece_observation_hold_numpy_geometry():
    contour = np.array([[[0, 0]], [[4, 0]], [[4, 4]], [[0, 4]]], dtype=np.int32)
    vertices = contour[:, 0, :]
    piece = PieceObservation(
        instance_id=1,
        contour=contour,
        vertices_px=vertices,
        centroid_px=(2.0, 2.0),
        grip_point_px=(2.0, 2.0),
        grip_clearance_px=2.0,
        area_px2=16.0,
        perimeter_px=16.0,
    )
    mask = np.zeros((5, 5), dtype=np.uint8)
    debug_data = DetectionDebugData(
        raw_white_mask=mask,
        cleaned_white_mask=mask.copy(),
        candidates=[],
    )

    assert piece.vertices_px.shape == (4, 2)
    assert debug_data.cleaned_white_mask.shape == (5, 5)
