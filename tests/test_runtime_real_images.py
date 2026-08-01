from pathlib import Path

import pytest

from piece_vision.runtime.application import build_image_application
from piece_vision.runtime.protocol import PuzzleMode, VisionMessageKind
from piece_vision.runtime.puzzle_session import SessionPhase


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("image_name", "mode"),
    [
        ("黑底白纸3.jpg", PuzzleMode.FIXED_FOUR),
        ("黑底白纸3.jpg", PuzzleMode.UNKNOWN_WHITE),
        ("黑底白纸4.jpg", PuzzleMode.FIXED_FOUR),
        ("黑底白纸4.jpg", PuzzleMode.UNKNOWN_WHITE),
        ("黑底白纸5.jpg", PuzzleMode.FIXED_FOUR),
        ("黑底白纸5.jpg", PuzzleMode.UNKNOWN_WHITE),
    ],
)
def test_real_image_completes_protocol_loop(image_name, mode):
    application = build_image_application(
        image_path=ROOT / image_name,
        corners_path=ROOT / "tests/fixtures/real_a4_corners.json",
        config_path=ROOT / "config/runtime_v1.json",
    )

    try:
        result = application.run_mock(mode)
    finally:
        application.stop()

    assert result.success is True
    assert result.ack_before_ready is True
    assert result.piece_count == 4
    assert len(result.pick_responses) == 4
    assert len(result.place_responses) == 4
    assert all(
        response.kind is VisionMessageKind.PICK
        and response.delta_theta_deg is not None
        for response in result.pick_responses
    )
    assert all(
        response.kind is VisionMessageKind.PLACE
        and response.delta_theta_deg is None
        for response in result.place_responses
    )
    assert result.final_phase is SessionPhase.IDLE
    assert result.failure_reason is None
