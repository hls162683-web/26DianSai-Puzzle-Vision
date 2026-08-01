import json
from pathlib import Path

import numpy as np
import pytest

from piece_vision.coordinate_mapper import CoordinateMapper
from piece_vision.runtime.offline_case import (
    OfflineCaseLoader,
    StillImageSource,
)


ROOT = Path(__file__).resolve().parents[1]


def test_still_image_source_returns_stable_snapshot_and_safe_copy():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    source = StillImageSource(frame)

    first = source.latest()
    first.frame[0, 0] = 255
    second = source.latest()

    assert second.frame_id == 1
    assert second.frame.shape == (480, 640, 3)
    assert second.frame.dtype == np.uint8
    assert second.frame[0, 0].tolist() == [0, 0, 0]
    assert second.captured_monotonic_s == first.captured_monotonic_s


def test_still_image_source_can_return_shared_readonly_frame():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    source = StillImageSource(frame)

    snapshot = source.latest(copy_frame=False)

    assert snapshot.frame.flags.writeable is False
    with pytest.raises(ValueError):
        snapshot.frame[0, 0] = 255


@pytest.mark.parametrize(
    "frame",
    [
        np.zeros((240, 320, 3), dtype=np.uint8),
        np.zeros((480, 640), dtype=np.uint8),
        np.zeros((480, 640, 3), dtype=np.float32),
        "not-an-image",
    ],
)
def test_still_image_source_rejects_non_runtime_frames(frame):
    with pytest.raises(ValueError, match="frame_must_be_640x480_bgr_uint8"):
        StillImageSource(frame)


def test_loader_builds_real_case_and_maps_runtime_corners_to_a4():
    case = OfflineCaseLoader().load(
        ROOT / "黑底白纸3.jpg",
        ROOT / "tests/fixtures/real_a4_corners.json",
    )

    assert case.image_path == ROOT / "黑底白纸3.jpg"
    assert case.native_image_size_px == (1706, 1279)
    assert case.runtime_image_size_px == (640, 480)
    assert case.native_corners_px.shape == (4, 2)
    assert case.runtime_corners_px.shape == (4, 2)
    mapped = CoordinateMapper().map_points(
        case.runtime_corners_px,
        calibration=case.calibration,
    )
    np.testing.assert_allclose(
        mapped,
        [[0.0, 0.0], [297.0, 0.0], [297.0, 210.0], [0.0, 210.0]],
        atol=0.05,
    )
    assert case.source.latest().frame.shape == (480, 640, 3)


def test_loader_rejects_unreadable_image(tmp_path):
    fixture = tmp_path / "corners.json"
    fixture.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="cannot_read_input_image"):
        OfflineCaseLoader().load(tmp_path / "missing.jpg", fixture)


def test_loader_rejects_missing_fixture_entry(tmp_path):
    fixture = tmp_path / "corners.json"
    fixture.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="no_a4_corners_for_image"):
        OfflineCaseLoader().load(ROOT / "黑底白纸3.jpg", fixture)


def test_loader_rejects_fixture_size_mismatch(tmp_path):
    fixture = tmp_path / "corners.json"
    fixture.write_text(
        json.dumps(
            {
                "黑底白纸3.jpg": {
                    "image_size_px": [640, 480],
                    "corners_px_tl_tr_br_bl": [
                        [0, 0],
                        [639, 0],
                        [639, 479],
                        [0, 479],
                    ],
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="image_size_does_not_match_fixture"):
        OfflineCaseLoader().load(ROOT / "黑底白纸3.jpg", fixture)


def test_loader_rejects_nonfinite_fixture_corners(tmp_path):
    fixture = tmp_path / "corners.json"
    fixture.write_text(
        json.dumps(
            {
                "黑底白纸3.jpg": {
                    "image_size_px": [1706, 1279],
                    "corners_px_tl_tr_br_bl": [
                        [0, 38],
                        [1705, 0],
                        [1705, 1278],
                        [0, float("nan")],
                    ],
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="invalid_a4_corners"):
        OfflineCaseLoader().load(ROOT / "黑底白纸3.jpg", fixture)
