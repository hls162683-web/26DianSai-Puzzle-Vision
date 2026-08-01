import numpy as np
import pytest

from piece_vision.geometric_solver.validation import (
    intersection_area,
    measure_layout,
)


def test_exact_partition_has_full_rectangle_fill():
    polygons = [
        np.array([[0, 0], [50, 0], [50, 60], [0, 60]], dtype=float),
        np.array([[50, 0], [100, 0], [100, 60], [50, 60]], dtype=float),
    ]

    metrics = measure_layout(polygons)

    assert metrics.long_side_mm == pytest.approx(100.0)
    assert metrics.short_side_mm == pytest.approx(60.0)
    assert metrics.piece_area_sum_mm2 == pytest.approx(6000.0)
    assert metrics.rectangle_area_mm2 == pytest.approx(6000.0)
    assert metrics.overlap_area_mm2 == pytest.approx(0.0, abs=1e-5)
    assert metrics.gap_area_mm2 == pytest.approx(0.0, abs=1e-5)
    assert metrics.defect_ratio == pytest.approx(0.0, abs=1e-8)
    assert metrics.dimension_error_ratio == pytest.approx(0.0, abs=1e-8)
    assert metrics.boundary_error_mm == pytest.approx(0.0, abs=1e-8)
    assert metrics.max_pair_overlap_mm2 == pytest.approx(0.0, abs=1e-5)
    assert metrics.union_area_mm2 == pytest.approx(6000.0, abs=1e-5)
    assert metrics.component_count == 1
    assert metrics.hole_area_mm2 == pytest.approx(0.0)
    assert metrics.fill_ratio == pytest.approx(1.0, abs=1e-5)
    assert metrics.center_mm == pytest.approx((50.0, 30.0))
    assert np.linalg.norm(metrics.long_axis_unit) == pytest.approx(1.0)


def test_overlap_is_measured_in_square_millimeters():
    polygon_a = np.array(
        [[0, 0], [60, 0], [60, 60], [0, 60]],
        dtype=float,
    )
    polygon_b = np.array(
        [[50, 0], [100, 0], [100, 60], [50, 60]],
        dtype=float,
    )

    assert intersection_area(polygon_a, polygon_b) == pytest.approx(600.0)
    metrics = measure_layout([polygon_a, polygon_b])
    assert metrics.piece_area_sum_mm2 == pytest.approx(6600.0)
    assert metrics.overlap_area_mm2 == pytest.approx(600.0)
    assert metrics.gap_area_mm2 == pytest.approx(0.0, abs=1e-4)
    assert metrics.defect_ratio == pytest.approx(600.0 / 6600.0)
    assert metrics.max_pair_overlap_mm2 == pytest.approx(600.0)
    assert metrics.union_area_mm2 == pytest.approx(6000.0, abs=1e-4)
    assert metrics.fill_ratio == pytest.approx(1.0)


def test_small_allowed_overlap_is_separate_from_total_fill():
    polygon_a = np.array(
        [[0, 0], [51, 0], [51, 60], [0, 60]],
        dtype=float,
    )
    polygon_b = np.array(
        [[50, 0], [100, 0], [100, 60], [50, 60]],
        dtype=float,
    )

    metrics = measure_layout([polygon_a, polygon_b])

    assert metrics.max_pair_overlap_mm2 == pytest.approx(60.0)
    assert metrics.overlap_area_mm2 == pytest.approx(60.0)
    assert metrics.fill_ratio == pytest.approx(1.0)


def test_missing_middle_area_fails_fill_ratio():
    polygons = [
        np.array([[0, 0], [40, 0], [40, 60], [0, 60]], dtype=float),
        np.array([[60, 0], [100, 0], [100, 60], [60, 60]], dtype=float),
    ]

    metrics = measure_layout(polygons)

    assert metrics.fill_ratio == pytest.approx(0.8)
    assert metrics.gap_area_mm2 == pytest.approx(1200.0)
    assert metrics.overlap_area_mm2 == pytest.approx(0.0)
    assert metrics.defect_ratio == pytest.approx(0.25)
    assert metrics.boundary_error_mm == pytest.approx(3.75)
    assert metrics.component_count == 2


def test_rectangular_ring_reports_one_enclosed_hole():
    polygons = [
        np.array([[0, 0], [100, 0], [100, 10], [0, 10]], dtype=float),
        np.array([[0, 50], [100, 50], [100, 60], [0, 60]], dtype=float),
        np.array([[0, 10], [10, 10], [10, 50], [0, 50]], dtype=float),
        np.array([[90, 10], [100, 10], [100, 50], [90, 50]], dtype=float),
    ]

    metrics = measure_layout(polygons)

    assert metrics.component_count == 1
    assert metrics.hole_area_mm2 == pytest.approx(3200.0, abs=100.0)
    assert metrics.union_area_mm2 == pytest.approx(2800.0, abs=1e-4)
    assert metrics.gap_area_mm2 == pytest.approx(3200.0, abs=1e-4)
    assert metrics.defect_ratio == pytest.approx(3200.0 / 2800.0)
    assert metrics.fill_ratio == pytest.approx(2800.0 / 6000.0)


def test_union_area_does_not_double_count_overlap():
    polygons = [
        np.array([[0, 0], [60, 0], [60, 60], [0, 60]], dtype=float),
        np.array([[50, 0], [100, 0], [100, 60], [50, 60]], dtype=float),
    ]

    metrics = measure_layout(polygons)

    assert metrics.union_area_mm2 == pytest.approx(6000.0, abs=1e-4)
    assert metrics.rectangle_area_mm2 == pytest.approx(6000.0)
    assert metrics.fill_ratio == pytest.approx(1.0)


def test_nearly_shared_real_edges_are_not_reported_as_full_overlap():
    polygon_a = np.array(
        [
            [3.92347378, -42.92028113],
            [17.93858108, 29.50504753],
            [8.13218682, 57.50020279],
            [-23.75610254, -31.77700995],
        ],
        dtype=float,
    )
    polygon_b = np.array(
        [
            [18.00322310, 29.83909562],
            [3.85883176, -43.25432922],
            [11.14409455, -49.38243858],
            [32.90277662, -13.82661572],
        ],
        dtype=float,
    )

    assert intersection_area(polygon_a, polygon_b) == pytest.approx(
        0.0,
        abs=1e-6,
    )


def test_non_theoretical_rectangle_is_measured_instead_of_rejected():
    width = 84.9
    height = 60.0
    polygon = np.array(
        [[0, 0], [width, 0], [width, height], [0, height]],
        dtype=float,
    )

    metrics = measure_layout([polygon])

    assert metrics.defect_ratio == pytest.approx(0.0, abs=1e-6)
    assert metrics.dimension_error_ratio == pytest.approx(
        (90.0 - width) / 90.0
    )


def test_measure_layout_rejects_empty_input():
    with pytest.raises(ValueError, match="polygons"):
        measure_layout([])


def test_measure_layout_rejects_non_positive_raster_scale():
    polygon = np.array(
        [[0, 0], [100, 0], [100, 60], [0, 60]],
        dtype=float,
    )

    with pytest.raises(ValueError, match="raster_scale_px_per_mm"):
        measure_layout([polygon], raster_scale_px_per_mm=0.0)
