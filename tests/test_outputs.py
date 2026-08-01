import json

import cv2
import numpy as np

from demo_detect import main
from piece_vision.config import DetectionParams
from piece_vision.detector import PieceDetector
from piece_vision.exporter import save_detection_json
from piece_vision.types import DetectionResult, PieceObservation
from piece_vision.visualizer import draw_candidate_debug, draw_detection


def make_detected_frame():
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.fillPoly(
        frame,
        [np.array([[30, 30], [110, 30], [70, 100]], dtype=np.int32)],
        (255, 255, 255),
    )
    cv2.rectangle(frame, (170, 100), (240, 170), (255, 255, 255), thickness=-1)
    return frame, PieceDetector().detect(frame, debug=True)


def test_visualizers_return_annotated_copies_without_mutating_input():
    frame, result = make_detected_frame()
    original = frame.copy()

    annotated = draw_detection(frame, result)
    candidates = draw_candidate_debug(frame, result)

    assert np.array_equal(frame, original)
    assert annotated.shape == frame.shape
    assert candidates.shape == frame.shape
    assert not np.array_equal(annotated, frame)
    assert not np.array_equal(candidates, frame)


def test_detection_overlay_marks_centroid_not_legacy_incircle_grip_point():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    contour = np.array(
        [[[20, 20]], [[80, 20]], [[80, 80]], [[20, 80]]],
        dtype=np.int32,
    )
    result = DetectionResult(
        pieces=[
            PieceObservation(
                instance_id=1,
                contour=contour,
                vertices_px=contour[:, 0, :],
                centroid_px=(50.0, 50.0),
                grip_point_px=(30.0, 30.0),
                grip_clearance_px=20.0,
                area_px2=3600.0,
                perimeter_px=240.0,
            )
        ],
        params=DetectionParams(),
        debug=None,
    )

    annotated = draw_detection(frame, result)

    assert annotated[50, 50].tolist() == [255, 0, 255]
    assert annotated[30, 30].tolist() == [0, 0, 0]


def test_exporter_writes_params_piece_geometry_and_candidate_decisions(tmp_path):
    frame, result = make_detected_frame()
    output_path = tmp_path / "nested" / "result.json"

    save_detection_json(output_path, frame.shape, result)

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["image"] == {"height": 240, "width": 320, "channels": 3}
    assert payload["piece_count"] == 2
    assert payload["params"]["mask"]["value_min"] == 150
    assert len(payload["pieces"]) == 2
    assert payload["pieces"][0]["instance_id"] == 1
    assert len(payload["pieces"][0]["vertices_px"]) >= 3
    assert payload["candidates"]
    assert all("reject_reasons" in candidate for candidate in payload["candidates"])


def test_demo_writes_all_debug_artifacts_and_returns_success(tmp_path):
    frame, _ = make_detected_frame()
    input_path = tmp_path / "sample.jpg"
    output_dir = tmp_path / "artifacts"
    assert cv2.imwrite(str(input_path), frame)

    status = main(
        [
            str(input_path),
            "--output-dir",
            str(output_dir),
            "--expected-count",
            "2",
            "--white-v-min",
            "149",
        ]
    )

    assert status == 0
    expected_names = {
        "sample_mask_raw.png",
        "sample_mask_clean.png",
        "sample_candidates.jpg",
        "sample_annotated.jpg",
        "sample_result.json",
    }
    assert {path.name for path in output_dir.iterdir()} == expected_names
    payload = json.loads(
        (output_dir / "sample_result.json").read_text(encoding="utf-8")
    )
    assert payload["params"]["mask"]["value_min"] == 149


def test_demo_keeps_artifacts_when_piece_count_mismatches(tmp_path):
    frame, _ = make_detected_frame()
    input_path = tmp_path / "sample.jpg"
    output_dir = tmp_path / "artifacts"
    assert cv2.imwrite(str(input_path), frame)

    status = main(
        [
            str(input_path),
            "--output-dir",
            str(output_dir),
            "--expected-count",
            "4",
        ]
    )

    assert status == 3
    assert (output_dir / "sample_result.json").exists()


def test_demo_returns_two_when_input_cannot_be_read(tmp_path):
    status = main([str(tmp_path / "missing.jpg")])

    assert status == 2
