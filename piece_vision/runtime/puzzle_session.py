"""Cached V2 puzzle-session state, independent of hardware and geometry."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence

from piece_vision.runtime.board_frame import ControlMovePlan
from piece_vision.runtime.protocol import (
    PICK_COMMANDS,
    PLACE_COMMANDS,
    CommandCode,
    PuzzleMode,
)


class SessionPhase(Enum):
    IDLE = "idle"
    PLANNING = "planning"
    READY = "ready"
    EXECUTING = "executing"
    DONE = "done"
    FAILED = "failed"


class ResponseKind(Enum):
    READY = "ready"
    PICK = "pick"
    PLACE = "place"


@dataclass(frozen=True)
class SessionResponse:
    kind: ResponseKind
    piece_count: int | None = None
    request_code: CommandCode | None = None
    move_delta_mm: tuple[float, float] | None = None
    delta_theta_deg: float | None = None


@dataclass(frozen=True)
class PlanRequest:
    requested_mode: PuzzleMode
    effective_mode: PuzzleMode


@dataclass(frozen=True)
class PreparedAction:
    request_code: CommandCode
    plan_index: int
    request_position: int
    nominal_response: SessionResponse
    repeated: bool = False


@dataclass(frozen=True)
class SessionSnapshot:
    requested_mode: PuzzleMode | None
    effective_mode: PuzzleMode | None
    plans: tuple[ControlMovePlan, ...]
    current_index: int
    phase: SessionPhase
    expected_request: CommandCode | None
    last_request: CommandCode | None
    last_response: SessionResponse | None
    last_failure: str | None


REQUEST_SEQUENCE = (
    CommandCode.PICK_1,
    CommandCode.PLACE_1,
    CommandCode.PICK_2,
    CommandCode.PLACE_2,
    CommandCode.PICK_3,
    CommandCode.PLACE_3,
    CommandCode.PICK_4,
    CommandCode.PLACE_4,
)


class PuzzleSession:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._requested_mode: PuzzleMode | None = None
        self._effective_mode: PuzzleMode | None = None
        self._plans: tuple[ControlMovePlan, ...] = ()
        self._request_position = 0
        self._current_index = 0
        self._phase = SessionPhase.IDLE
        self._expected_request: CommandCode | None = None
        self._last_request: CommandCode | None = None
        self._last_response: SessionResponse | None = None
        self._ready_response: SessionResponse | None = None
        self._last_failure: str | None = None

    def request_mode(
        self,
        requested_mode: PuzzleMode,
        effective_mode: PuzzleMode,
    ) -> PlanRequest | SessionResponse | None:
        if not isinstance(requested_mode, PuzzleMode):
            raise ValueError("requested_mode_must_be_PuzzleMode")
        if not isinstance(effective_mode, PuzzleMode):
            raise ValueError("effective_mode_must_be_PuzzleMode")

        if self._phase is SessionPhase.IDLE:
            self._requested_mode = requested_mode
            self._effective_mode = effective_mode
            self._phase = SessionPhase.PLANNING
            return PlanRequest(requested_mode, effective_mode)

        if requested_mode is not self._requested_mode:
            return None
        if self._phase in (SessionPhase.PLANNING, SessionPhase.FAILED):
            return None
        return self._ready_response

    def install_plans(
        self,
        plans: Sequence[ControlMovePlan],
    ) -> SessionResponse:
        if self._phase is not SessionPhase.PLANNING:
            raise ValueError("install_plans_requires_PLANNING_phase")
        plan_tuple = self._validated_plans(plans)
        if (
            self._effective_mode is PuzzleMode.FIXED_FOUR
            and len(plan_tuple) != 4
        ):
            raise ValueError("fixed_mode_requires_four_plans")

        self._plans = plan_tuple
        self._request_position = 0
        self._current_index = 0
        self._expected_request = REQUEST_SEQUENCE[0]
        self._last_request = None
        self._last_response = None
        self._last_failure = None
        self._phase = SessionPhase.READY
        self._ready_response = SessionResponse(
            kind=ResponseKind.READY,
            piece_count=len(plan_tuple),
        )
        return self._ready_response

    @staticmethod
    def _validated_plans(
        plans: Sequence[ControlMovePlan],
    ) -> tuple[ControlMovePlan, ...]:
        if isinstance(plans, (str, bytes, bytearray)):
            raise ValueError("plans_must_be_ControlMovePlan_sequence")
        try:
            plan_tuple = tuple(plans)
        except TypeError as error:
            raise ValueError("plans_must_be_ControlMovePlan_sequence") from error
        if not plan_tuple or not all(
            isinstance(plan, ControlMovePlan) for plan in plan_tuple
        ):
            raise ValueError("plans_must_be_ControlMovePlan_sequence")
        if len(plan_tuple) > 4:
            raise ValueError("plan_count_must_be_in_range_1_to_4")
        return plan_tuple

    def fail_planning(self, reason: str) -> None:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason_must_be_nonempty_string")
        if self._phase is not SessionPhase.PLANNING:
            raise ValueError("fail_planning_requires_PLANNING_phase")
        self._plans = ()
        self._request_position = 0
        self._current_index = 0
        self._expected_request = None
        self._last_request = None
        self._last_response = None
        self._ready_response = None
        self._last_failure = reason
        self._phase = SessionPhase.FAILED

    def handle_action(
        self,
        command: CommandCode,
    ) -> SessionResponse | None:
        prepared = self.prepare_action(command)
        if prepared is None:
            return None
        return self.commit_action(prepared, prepared.nominal_response)

    def prepare_action(
        self,
        command: CommandCode,
    ) -> PreparedAction | None:
        if not isinstance(command, CommandCode):
            raise ValueError("command_must_be_CommandCode")
        if command not in PICK_COMMANDS and command not in PLACE_COMMANDS:
            return None
        if command is self._last_request:
            if self._last_response is None or self._request_position <= 0:
                raise RuntimeError("cached_action_response_unavailable")
            previous_position = self._request_position - 1
            return PreparedAction(
                request_code=command,
                plan_index=previous_position // 2,
                request_position=previous_position,
                nominal_response=self._last_response,
                repeated=True,
            )
        if command is not self._expected_request:
            return None
        if self._phase not in (SessionPhase.READY, SessionPhase.EXECUTING):
            return None

        response = self._response_for_current_request(command)
        return PreparedAction(
            request_code=command,
            plan_index=self._request_position // 2,
            request_position=self._request_position,
            nominal_response=response,
            repeated=False,
        )

    def commit_action(
        self,
        prepared: PreparedAction,
        response: SessionResponse,
    ) -> SessionResponse:
        if not isinstance(prepared, PreparedAction):
            raise ValueError("prepared_must_be_PreparedAction")
        if not isinstance(response, SessionResponse):
            raise ValueError("response_must_be_SessionResponse")
        if prepared.repeated:
            if (
                prepared.request_code is self._last_request
                and response == self._last_response
            ):
                return response
            raise ValueError("prepared_action_is_stale")
        if (
            prepared.request_position != self._request_position
            or prepared.plan_index != self._request_position // 2
            or prepared.request_code is not self._expected_request
            or self._phase not in (SessionPhase.READY, SessionPhase.EXECUTING)
        ):
            raise ValueError("prepared_action_is_stale")
        nominal = self._response_for_current_request(prepared.request_code)
        if (
            response.kind is not nominal.kind
            or response.request_code is not prepared.request_code
            or response.move_delta_mm is None
            or (
                response.kind is ResponseKind.PICK
                and response.delta_theta_deg is None
            )
        ):
            raise ValueError("response_does_not_match_prepared_action")

        command = prepared.request_code
        self._last_request = command
        self._last_response = response
        self._request_position += 1

        sequence_length = len(self._plans) * 2
        if self._request_position >= sequence_length:
            self._current_index = len(self._plans)
            self._expected_request = None
            self._phase = SessionPhase.DONE
        else:
            self._current_index = self._request_position // 2
            self._expected_request = REQUEST_SEQUENCE[self._request_position]
            self._phase = SessionPhase.EXECUTING
        return response

    def _response_for_current_request(
        self,
        command: CommandCode,
    ) -> SessionResponse:
        plan = self._plans[self._request_position // 2]
        if command in PICK_COMMANDS:
            return SessionResponse(
                kind=ResponseKind.PICK,
                request_code=command,
                move_delta_mm=plan.pick_delta_mm,
                delta_theta_deg=plan.delta_theta_deg,
            )
        return SessionResponse(
            kind=ResponseKind.PLACE,
            request_code=command,
            move_delta_mm=plan.place_delta_mm,
        )

    def snapshot(self) -> SessionSnapshot:
        return SessionSnapshot(
            requested_mode=self._requested_mode,
            effective_mode=self._effective_mode,
            plans=self._plans,
            current_index=self._current_index,
            phase=self._phase,
            expected_request=self._expected_request,
            last_request=self._last_request,
            last_response=self._last_response,
            last_failure=self._last_failure,
        )
