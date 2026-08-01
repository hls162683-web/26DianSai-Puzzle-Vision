from pathlib import Path

import pytest

from demo_fixed_solve import solve_fixed_still_image


@pytest.mark.parametrize(
    "image_name",
    ["黑底白纸3.jpg", "黑底白纸4.jpg", "黑底白纸5.jpg"],
)
def test_fixed_real_image_produces_known_rectangle(
    tmp_path,
    image_name,
):
    result = solve_fixed_still_image(
        image_path=image_name,
        corners_path="tests/fixtures/real_a4_corners.json",
        output_dir=tmp_path,
    )

    assert result["detected_count"] == 4
    assert sorted(result["vertex_counts_px"]) == [3, 4, 4, 4]
    assert result["success"] is True
    assert [plan["template_id"] for plan in result["plans"]] == [1, 2, 3, 4]
    assert max(plan["fit_rms_mm"] for plan in result["plans"]) <= 2.5
    assert result["target_size_mm"] == pytest.approx([100.0, 60.0])
    stem = Path(image_name).stem
    assert (tmp_path / f"{stem}_fixed_detected.jpg").is_file()
    assert (tmp_path / f"{stem}_fixed_solution.png").is_file()
    assert (tmp_path / f"{stem}_fixed_result.json").is_file()
