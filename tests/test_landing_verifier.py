import numpy as np
import pytest
from types import SimpleNamespace

from piece_vision.config import DetectionParams
from piece_vision.metric_types import MetricPieceObservation, PiecePlacementPlan
from piece_vision.runtime.landing_verifier import (
    LandingVerifier,
    right_piece_search_mask,
)
from piece_vision.runtime.protocol import PuzzleMode


def _observation(instance_id, vertices):
    vertices = np.asarray(vertices, dtype=np.float64)
    centroid = vertices.mean(axis=0)
    return MetricPieceObservation(
        instance_id=instance_id,
        vertices_mm=vertices,
        centroid_mm=tuple(centroid),
        grip_point_mm=tuple(centroid),
    )


def _plan(instance_id, target_centroid):
    return PiecePlacementPlan(
        instance_id=instance_id,
        template_id=instance_id,
        current_centroid_mm=(5.0, 5.0),
        current_theta_deg=0.0,
        target_centroid_mm=target_centroid,
        target_theta_deg=0.0,
        delta_theta_deg=0.0,
        pick_grip_mm=(5.0, 5.0),
        place_grip_mm=target_centroid,
        fit_rms_mm=0.0,
    )


def test_evaluate_reports_a4_position_angle_vertex_and_overlap_errors():
    first_vertices = np.array(
        [[5 - 10 / 3, 5 - 10 / 3], [5 + 20 / 3, 5 - 10 / 3], [5 - 10 / 3, 5 + 20 / 3]]
    )
    second_vertices = np.array(
        [[5 - 8 / 3, 5 - 8 / 3], [5 + 16 / 3, 5 - 8 / 3], [5 - 8 / 3, 5 + 16 / 3]]
    )
    expected = [
        _observation(1, first_vertices),
        _observation(2, second_vertices),
    ]
    plans = [_plan(1, (200.0, 60.0)), _plan(2, (220.0, 60.0))]
    first_target = first_vertices - (5.0, 5.0) + (200.0, 60.0)
    second_target = second_vertices - (5.0, 5.0) + (220.0, 60.0)
    second_actual = (
        (np.array([[0.0, -1.0], [1.0, 0.0]]) @ (second_target - (220.0, 60.0)).T).T
        + (220.0, 60.0)
    )
    actual = [
        _observation(41, first_target + (2.0, -1.0)),
        _observation(42, second_actual),
    ]

    result = LandingVerifier().evaluate(expected, plans, actual)

    assert result.success is True
    assert [item.instance_id for item in result.pieces] == [1, 2]
    assert result.pieces[0].position_error_mm == pytest.approx((2.0, -1.0))
    assert result.pieces[0].angle_error_deg == pytest.approx(0.0)
    assert result.pieces[0].max_vertex_distance_mm == pytest.approx(
        np.sqrt(5.0)
    )
    assert result.pieces[1].angle_error_deg == pytest.approx(90.0)
    assert result.total_overlap_area_mm2 == pytest.approx(0.0)


def test_evaluate_refuses_to_claim_per_piece_metrics_when_count_differs():
    expected = [_observation(1, [[0, 0], [10, 0], [0, 10]])]
    result = LandingVerifier().evaluate(
        expected,
        [_plan(1, (200.0, 60.0))],
        [],
    )

    assert result.success is False
    assert result.failure_reason == "landing_wrong_piece_count"
    assert result.pieces == ()


def test_evaluate_reports_vertex_count_mismatch_instead_of_infinite_metrics():
    expected = [_observation(1, [[0, 0], [10, 0], [0, 10]])]
    actual = [_observation(9, [[195, 55], [205, 55], [205, 65], [195, 65]])]

    result = LandingVerifier().evaluate(
        expected,
        [_plan(1, (200.0, 60.0))],
        actual,
    )

    assert result.success is False
    assert result.failure_reason == "landing_vertex_count_mismatch"


def test_verify_uses_only_right_half_and_maps_with_frozen_h_calibration():
    calibration = SimpleNamespace(
        plane_mapping=SimpleNamespace(
            raw_image_corners_px=np.array(
                [[100.0, 100.0], [540.0, 100.0], [540.0, 380.0], [100.0, 380.0]]
            )
        )
    )
    original = _observation(1, [[0, 0], [10, 0], [0, 10]])
    actual = _observation(
        7,
        np.asarray(original.vertices_mm)
        - np.asarray(original.centroid_mm)
        + (200.0, 60.0),
    )

    class Detector:
        def detect(self, frame, *, params, region_mask, debug):
            self.mask = region_mask
            return SimpleNamespace(pieces=("pixel-piece",))

    class Mapper:
        def map_pieces(self, pieces, *, image_size_px, calibration):
            self.calibration = calibration
            return SimpleNamespace(
                success=True,
                observations=(actual,),
                failure_reason=None,
            )

    detector = Detector()
    mapper = Mapper()
    result = LandingVerifier(
        detector=detector,
        mapper=mapper,
        detection_params=DetectionParams(),
    ).verify(
        np.zeros((480, 640, 3), dtype=np.uint8),
        calibration=calibration,
        expected_observations=(original,),
        plans=(_plan(1, (200.0, 60.0)),),
        mode=PuzzleMode.UNKNOWN_WHITE,
    )

    assert result.success
    assert mapper.calibration is calibration
    assert detector.mask[240, 200] == 0
    assert detector.mask[240, 400] == 255
    assert result.overlay_frame is not None
    assert result.overlay_frame.shape == (630, 891, 3)


def test_right_mask_contains_no_pixels_outside_frozen_a4():
    calibration = SimpleNamespace(
        plane_mapping=SimpleNamespace(
            raw_image_corners_px=np.array(
                [[100.0, 100.0], [540.0, 100.0], [540.0, 380.0], [100.0, 380.0]]
            )
        )
    )

    mask = right_piece_search_mask((480, 640), calibration)

    assert mask[50, 500] == 0
    assert mask[240, 320] == 255
    assert mask[240, 539] == 255
