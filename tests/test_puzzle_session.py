import pytest

from piece_vision.runtime.board_frame import ControlMovePlan
from piece_vision.runtime.protocol import CommandCode, PuzzleMode
from piece_vision.runtime.puzzle_session import (
    PlanRequest,
    PreparedAction,
    PuzzleSession,
    ResponseKind,
    SessionPhase,
    SessionResponse,
)


def make_plan(index):
    return ControlMovePlan(
        instance_id=index,
        template_id=index,
        pick_delta_mm=(-80.0 + index, -31.0),
        place_delta_mm=(52.5, 91.0 + index),
        delta_theta_deg=-10.0 * index,
    )


def prepare_session(count=2, mode=PuzzleMode.UNKNOWN_WHITE):
    session = PuzzleSession()
    request = session.request_mode(mode, mode)
    assert isinstance(request, PlanRequest)
    ready = session.install_plans(
        [make_plan(index) for index in range(1, count + 1)]
    )
    return session, ready


def test_ready_reports_piece_count_without_repeating_mode():
    _, ready = prepare_session(count=3)

    assert ready == SessionResponse(
        kind=ResponseKind.READY,
        piece_count=3,
    )


def test_session_follows_exact_slot_sequence_and_finishes_without_all_done():
    session, _ = prepare_session(count=2)

    pick_1 = session.handle_action(CommandCode.PICK_1)
    place_1 = session.handle_action(CommandCode.PLACE_1)
    pick_2 = session.handle_action(CommandCode.PICK_2)
    place_2 = session.handle_action(CommandCode.PLACE_2)

    assert pick_1 == SessionResponse(
        kind=ResponseKind.PICK,
        request_code=CommandCode.PICK_1,
        move_delta_mm=(-79.0, -31.0),
        delta_theta_deg=-10.0,
    )
    assert place_1 == SessionResponse(
        kind=ResponseKind.PLACE,
        request_code=CommandCode.PLACE_1,
        move_delta_mm=(52.5, 92.0),
    )
    assert pick_2.request_code is CommandCode.PICK_2
    assert pick_2.delta_theta_deg == -20.0
    assert place_2.request_code is CommandCode.PLACE_2
    assert place_2.delta_theta_deg is None
    assert session.snapshot().phase is SessionPhase.DONE
    assert session.snapshot().expected_request is None


def test_only_last_request_is_idempotent_and_does_not_advance():
    session, _ = prepare_session()

    first_pick = session.handle_action(CommandCode.PICK_1)
    pick_retry = session.handle_action(CommandCode.PICK_1)

    assert pick_retry == first_pick
    assert session.snapshot().expected_request is CommandCode.PLACE_1

    first_place = session.handle_action(CommandCode.PLACE_1)
    place_retry = session.handle_action(CommandCode.PLACE_1)

    assert place_retry == first_place
    assert session.snapshot().expected_request is CommandCode.PICK_2


def test_prepare_action_exposes_nominal_response_without_advancing():
    session, _ = prepare_session()
    before = session.snapshot()

    prepared = session.prepare_action(CommandCode.PICK_1)

    assert prepared == PreparedAction(
        request_code=CommandCode.PICK_1,
        plan_index=0,
        request_position=0,
        nominal_response=SessionResponse(
            kind=ResponseKind.PICK,
            request_code=CommandCode.PICK_1,
            move_delta_mm=(-79.0, -31.0),
            delta_theta_deg=-10.0,
        ),
        repeated=False,
    )
    assert session.snapshot() == before


def test_commit_action_caches_custom_response_and_advances_once():
    session, _ = prepare_session()
    prepared = session.prepare_action(CommandCode.PICK_1)
    dynamic = SessionResponse(
        kind=ResponseKind.PICK,
        request_code=CommandCode.PICK_1,
        move_delta_mm=(-73.0, -29.0),
        delta_theta_deg=-10.0,
    )

    assert session.commit_action(prepared, dynamic) == dynamic
    assert session.snapshot().expected_request is CommandCode.PLACE_1
    repeated = session.prepare_action(CommandCode.PICK_1)
    assert repeated.repeated
    assert repeated.nominal_response == dynamic
    assert session.commit_action(repeated, dynamic) == dynamic
    assert session.snapshot().expected_request is CommandCode.PLACE_1


def test_stale_prepared_action_cannot_advance_a_later_slot():
    session, _ = prepare_session()
    first = session.prepare_action(CommandCode.PICK_1)
    duplicate_preparation = session.prepare_action(CommandCode.PICK_1)
    session.commit_action(first, first.nominal_response)

    with pytest.raises(ValueError, match="prepared_action_is_stale"):
        session.commit_action(
            duplicate_preparation,
            duplicate_preparation.nominal_response,
        )


def test_out_of_order_and_older_requests_are_silent_without_state_change():
    session, _ = prepare_session()

    assert session.handle_action(CommandCode.PICK_2) is None
    assert session.handle_action(CommandCode.PLACE_1) is None
    assert session.snapshot().expected_request is CommandCode.PICK_1

    session.handle_action(CommandCode.PICK_1)
    session.handle_action(CommandCode.PLACE_1)
    before = session.snapshot()

    assert session.handle_action(CommandCode.PICK_1) is None
    assert session.handle_action(CommandCode.PLACE_2) is None
    assert session.snapshot() == before


def test_last_place_retry_remains_idempotent_while_done():
    session, _ = prepare_session(count=1)
    session.handle_action(CommandCode.PICK_1)
    first = session.handle_action(CommandCode.PLACE_1)

    assert session.snapshot().phase is SessionPhase.DONE
    assert session.handle_action(CommandCode.PLACE_1) == first
    assert session.handle_action(CommandCode.PICK_1) is None


def test_fixed_mode_requires_exactly_four_plans():
    session = PuzzleSession()
    session.request_mode(PuzzleMode.FIXED_FOUR, PuzzleMode.FIXED_FOUR)

    with pytest.raises(ValueError, match="fixed_mode_requires_four_plans"):
        session.install_plans([make_plan(index) for index in range(1, 4)])

    assert session.snapshot().phase is SessionPhase.PLANNING


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_unknown_modes_accept_one_to_four_plans(count):
    session, ready = prepare_session(count=count)

    assert ready.piece_count == count
    assert session.snapshot().expected_request is CommandCode.PICK_1


def test_unknown_mode_rejects_more_than_four_plans():
    session = PuzzleSession()
    session.request_mode(
        PuzzleMode.UNKNOWN_WHITE,
        PuzzleMode.UNKNOWN_WHITE,
    )

    with pytest.raises(ValueError, match="plan_count_must_be_in_range_1_to_4"):
        session.install_plans([make_plan(index) for index in range(1, 6)])


def test_reset_clears_plans_progress_and_cached_response():
    session, _ = prepare_session()
    session.handle_action(CommandCode.PICK_1)

    assert session.reset() is None
    assert session.snapshot() == session.snapshot().__class__(
        requested_mode=None,
        effective_mode=None,
        plans=(),
        current_index=0,
        phase=SessionPhase.IDLE,
        expected_request=None,
        last_request=None,
        last_response=None,
        last_failure=None,
    )


def test_different_mode_is_ignored_until_reset():
    session, _ = prepare_session()

    assert session.request_mode(
        PuzzleMode.UNKNOWN_POKER,
        PuzzleMode.UNKNOWN_POKER,
    ) is None
    assert session.snapshot().requested_mode is PuzzleMode.UNKNOWN_WHITE


def test_same_ready_mode_resends_ready_without_replanning():
    session, ready = prepare_session()

    response = session.request_mode(
        PuzzleMode.UNKNOWN_WHITE,
        PuzzleMode.FIXED_FOUR,
    )

    assert response == ready
    assert session.snapshot().effective_mode is PuzzleMode.UNKNOWN_WHITE


def test_duplicate_mode_during_planning_is_silent():
    session = PuzzleSession()
    session.request_mode(PuzzleMode.FIXED_FOUR, PuzzleMode.FIXED_FOUR)

    assert session.request_mode(
        PuzzleMode.FIXED_FOUR,
        PuzzleMode.FIXED_FOUR,
    ) is None
    assert session.snapshot().phase is SessionPhase.PLANNING


def test_failed_planning_stays_silent_until_reset():
    session = PuzzleSession()
    session.request_mode(PuzzleMode.FIXED_FOUR, PuzzleMode.FIXED_FOUR)

    assert session.fail_planning("wrong_piece_count") is None
    assert session.snapshot().phase is SessionPhase.FAILED
    assert session.snapshot().last_failure == "wrong_piece_count"
    assert session.handle_action(CommandCode.PICK_1) is None
    assert session.request_mode(
        PuzzleMode.FIXED_FOUR,
        PuzzleMode.FIXED_FOUR,
    ) is None


@pytest.mark.parametrize("plans", [[], [object()], [make_plan(1), object()]])
def test_invalid_plan_installation_is_rejected_without_partial_state(plans):
    session = PuzzleSession()
    session.request_mode(
        PuzzleMode.UNKNOWN_WHITE,
        PuzzleMode.UNKNOWN_WHITE,
    )

    with pytest.raises(ValueError, match="plans"):
        session.install_plans(plans)

    assert session.snapshot().phase is SessionPhase.PLANNING
    assert session.snapshot().plans == ()


def test_install_plans_only_allowed_while_planning():
    with pytest.raises(ValueError, match="PLANNING"):
        PuzzleSession().install_plans([make_plan(1)])


def test_non_action_command_is_silent_and_wrong_type_is_rejected():
    session, _ = prepare_session()

    assert session.handle_action(CommandCode.FIXED_FOUR) is None
    with pytest.raises(ValueError, match="CommandCode"):
        session.handle_action(0x11)


def test_mode_and_failure_inputs_require_public_enum_and_nonempty_reason():
    session = PuzzleSession()
    with pytest.raises(ValueError, match="requested_mode"):
        session.request_mode(CommandCode.PICK_1, PuzzleMode.FIXED_FOUR)
    with pytest.raises(ValueError, match="effective_mode"):
        session.request_mode(PuzzleMode.FIXED_FOUR, CommandCode.PICK_1)
    with pytest.raises(ValueError, match="reason"):
        session.fail_planning("")
