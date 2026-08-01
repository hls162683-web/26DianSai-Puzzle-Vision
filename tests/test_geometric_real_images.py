from pathlib import Path

import pytest

from demo_geometric_solve import solve_geometric_still_image


@pytest.mark.parametrize(
    "image_name",
    ["黑底白纸3.jpg", "黑底白纸4.jpg", "黑底白纸5.jpg"],
)
def test_unknown_white_real_image_produces_rectangle(
    tmp_path,
    image_name,
):
    result = solve_geometric_still_image(
        image_path=image_name,
        corners_path="tests/fixtures/real_a4_corners.json",
        output_dir=tmp_path,
        max_solver_time_ms=10000,
    )

    assert result["mode"] == "unknown_white_0x02"
    assert result["detected_count"] == 4
    assert sorted(result["vertex_counts_px"]) == [3, 4, 4, 4]
    assert result["success"] is True
    assert len(result["plans"]) == 4
    assert 92.0 <= result["inferred_size_mm"][0] <= 108.0
    assert 52.0 <= result["inferred_size_mm"][1] <= 68.0
    assert result["elapsed_solver_ms"] > 0.0
    assert result["geometric_params"]["max_solver_time_ms"] == 10000

    stem = Path(image_name).stem
    assert (tmp_path / f"{stem}_geometric_detected.jpg").is_file()
    assert (tmp_path / f"{stem}_geometric_solution.png").is_file()
    assert (tmp_path / f"{stem}_geometric_result.json").is_file()
