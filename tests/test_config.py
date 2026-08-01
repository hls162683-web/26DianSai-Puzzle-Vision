from dataclasses import asdict

import pytest

from piece_vision.config import (
    ContourFilterParams,
    DetectionParams,
    MaskParams,
    PolygonParams,
)


def test_default_params_are_transparent_and_serializable():
    params = DetectionParams()

    assert asdict(params) == {
        "mask": {
            "saturation_max": 100,
            "value_min": 150,
            "morph_kernel_size": 3,
            "morph_open_iterations": 1,
        },
        "contour": {
            "min_area_ratio": 0.005,
            "max_area_ratio": 0.10,
            "border_margin_px": 2,
        },
        "polygon": {
            "epsilon_ratio": 0.01,
            "epsilon_min": 0.0025,
            "epsilon_max": 0.04,
            "epsilon_step": 0.005,
            "min_vertices": 3,
            "max_vertices": 5,
        },
    }


@pytest.mark.parametrize(
    ("factory", "field_name"),
    [
        (lambda: MaskParams(saturation_max=256), "saturation_max"),
        (lambda: MaskParams(value_min=-1), "value_min"),
        (lambda: MaskParams(morph_kernel_size=2), "morph_kernel_size"),
        (lambda: MaskParams(morph_open_iterations=-1), "morph_open_iterations"),
        (lambda: ContourFilterParams(min_area_ratio=0), "min_area_ratio"),
        (
            lambda: ContourFilterParams(min_area_ratio=0.2, max_area_ratio=0.1),
            "min_area_ratio",
        ),
        (lambda: ContourFilterParams(border_margin_px=-1), "border_margin_px"),
        (lambda: PolygonParams(epsilon_min=0), "epsilon_min"),
        (
            lambda: PolygonParams(epsilon_ratio=0.05, epsilon_max=0.04),
            "epsilon_ratio",
        ),
        (lambda: PolygonParams(epsilon_step=0), "epsilon_step"),
        (lambda: PolygonParams(min_vertices=2), "min_vertices"),
        (
            lambda: PolygonParams(min_vertices=6, max_vertices=5),
            "min_vertices",
        ),
    ],
)
def test_invalid_params_name_the_bad_field(factory, field_name):
    with pytest.raises(ValueError, match=field_name):
        factory()


@pytest.mark.parametrize(
    ("kwargs", "field_name"),
    [
        ({"mask": None}, "mask"),
        ({"contour": None}, "contour"),
        ({"polygon": None}, "polygon"),
    ],
)
def test_detection_params_reject_wrong_group_types(kwargs, field_name):
    with pytest.raises(ValueError, match=field_name):
        DetectionParams(**kwargs)
