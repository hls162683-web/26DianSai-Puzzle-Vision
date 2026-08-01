import pytest

from piece_vision.runtime.mode_selection import ModeResolver
from piece_vision.runtime.protocol import CommandCode, PuzzleMode


def test_web_override_wins_and_follow_restores_stm32_mode():
    resolver = ModeResolver()
    resolver.set_stm32_mode(PuzzleMode.FIXED_FOUR)
    resolver.set_web_override(PuzzleMode.UNKNOWN_POKER)
    assert resolver.effective_mode(PuzzleMode.FIXED_FOUR) is (
        PuzzleMode.UNKNOWN_POKER
    )

    resolver.set_web_override(None)

    assert resolver.effective_mode(PuzzleMode.FIXED_FOUR) is (
        PuzzleMode.FIXED_FOUR
    )


def test_snapshot_exposes_serial_override_and_effective_modes():
    resolver = ModeResolver()
    resolver.set_stm32_mode(PuzzleMode.UNKNOWN_WHITE)
    resolver.set_web_override(PuzzleMode.FIXED_FOUR)

    snapshot = resolver.snapshot()

    assert snapshot.stm32_mode is PuzzleMode.UNKNOWN_WHITE
    assert snapshot.web_override is PuzzleMode.FIXED_FOUR
    assert snapshot.effective_mode is PuzzleMode.FIXED_FOUR


def test_empty_resolver_has_no_effective_mode_until_request_is_supplied():
    resolver = ModeResolver()

    assert resolver.snapshot().effective_mode is None
    assert (
        resolver.effective_mode(PuzzleMode.UNKNOWN_POKER)
        is PuzzleMode.UNKNOWN_POKER
    )


def test_resolver_rejects_non_mode_values_without_changing_state():
    resolver = ModeResolver()
    resolver.set_stm32_mode(PuzzleMode.FIXED_FOUR)

    with pytest.raises(ValueError, match="stm32_mode"):
        resolver.set_stm32_mode(CommandCode.PICK_1)
    with pytest.raises(ValueError, match="web_override"):
        resolver.set_web_override(CommandCode.PLACE_1)
    with pytest.raises(ValueError, match="requested_mode"):
        resolver.effective_mode(CommandCode.PICK_1)

    assert resolver.snapshot().stm32_mode is PuzzleMode.FIXED_FOUR
