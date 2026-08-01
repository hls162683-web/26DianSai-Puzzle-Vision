"""Frozen visualization state for the one-shot official UART task."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from piece_vision.runtime.board_frame import ControlMovePlan
from piece_vision.runtime.protocol import (
    PICK_COMMANDS,
    PLACE_COMMANDS,
    CommandCode,
    PuzzleMode,
)
from piece_vision.runtime.puzzle_session import SessionPhase, SessionSnapshot


@dataclass(frozen=True)
class ActionExecutionDiagnostic:
    method: str
    command: CommandCode
    frame_id: int | None
    translation_px: tuple[float, float] | None
    camera_origin_yellow_mm: tuple[float, float] | None
    sent_delta_mm: tuple[float, float]
    elapsed_ms: float
    failure_reason: str | None
    target_a4_mm: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.method not in {"initial", "dynamic", "nominal_fallback"}:
            raise ValueError("invalid_action_localization_method")
        if not isinstance(self.command, CommandCode):
            raise ValueError("command_must_be_CommandCode")
        if self.frame_id is not None and (
            type(self.frame_id) is not int or self.frame_id < 0
        ):
            raise ValueError("frame_id_must_be_nonnegative_integer")
        if not isinstance(self.elapsed_ms, (int, float)) or self.elapsed_ms < 0:
            raise ValueError("elapsed_ms_must_be_nonnegative")


@dataclass(frozen=True)
class OfficialTaskSnapshot:
    generation: int
    phase: SessionPhase
    requested_mode: PuzzleMode | None
    effective_mode: PuzzleMode | None
    detection_frame: np.ndarray | None
    solution_frame: np.ndarray | None
    control_plans: tuple[ControlMovePlan, ...]
    active_slot: int | None
    active_action: str | None
    last_command: CommandCode | None
    action_localization: ActionExecutionDiagnostic | None
    action_history: tuple[ActionExecutionDiagnostic, ...]
    landing_verification: object | None = None
    failure_reason: str | None = None
    registration_diagnostics: dict[str, object] | None = None
    solver_diagnostics: object | None = None


class OfficialTaskMonitor:
    """Publish one frozen plan and lightweight execution-stage updates."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._generation = 0
        self._reset_fields()

    def _reset_fields(self) -> None:
        self._phase = SessionPhase.IDLE
        self._requested_mode: PuzzleMode | None = None
        self._effective_mode: PuzzleMode | None = None
        self._detection_frame: np.ndarray | None = None
        self._solution_frame: np.ndarray | None = None
        self._control_plans: tuple[ControlMovePlan, ...] = ()
        self._active_slot: int | None = None
        self._active_action: str | None = None
        self._last_command: CommandCode | None = None
        self._action_localization: ActionExecutionDiagnostic | None = None
        self._action_history: tuple[ActionExecutionDiagnostic, ...] = ()
        self._landing_verification: object | None = None
        self._failure_reason: str | None = None
        self._registration_diagnostics: dict[str, object] | None = None
        self._solver_diagnostics: object | None = None

    def begin(
        self,
        requested_mode: PuzzleMode,
        effective_mode: PuzzleMode,
    ) -> None:
        if not isinstance(requested_mode, PuzzleMode):
            raise ValueError("requested_mode_must_be_PuzzleMode")
        if not isinstance(effective_mode, PuzzleMode):
            raise ValueError("effective_mode_must_be_PuzzleMode")
        with self._lock:
            self._generation += 1
            self._reset_fields()
            self._phase = SessionPhase.PLANNING
            self._requested_mode = requested_mode
            self._effective_mode = effective_mode

    def publish_plan(
        self,
        *,
        detection_frame: np.ndarray | None,
        solution_frame: np.ndarray | None,
        control_plans: Sequence[ControlMovePlan],
        registration_diagnostics: dict[str, object] | None = None,
        solver_diagnostics: object | None = None,
    ) -> None:
        plans = tuple(control_plans)
        if not plans or not all(
            isinstance(plan, ControlMovePlan) for plan in plans
        ):
            raise ValueError("control_plans_must_be_nonempty")
        with self._lock:
            if self._phase is not SessionPhase.PLANNING:
                return
            self._detection_frame = self._copy_image(detection_frame)
            self._solution_frame = self._copy_image(solution_frame)
            self._control_plans = plans
            self._failure_reason = None
            self._registration_diagnostics = (
                dict(registration_diagnostics)
                if registration_diagnostics is not None
                else None
            )
            self._solver_diagnostics = solver_diagnostics
            self._phase = SessionPhase.READY

    def publish_failure(
        self,
        *,
        detection_frame: np.ndarray | None = None,
        solution_frame: np.ndarray | None = None,
        failure_reason: str | None = None,
        registration_diagnostics: dict[str, object] | None = None,
        solver_diagnostics: object | None = None,
    ) -> None:
        with self._lock:
            if self._phase is SessionPhase.PLANNING:
                self._detection_frame = self._copy_image(detection_frame)
                self._solution_frame = self._copy_image(solution_frame)
                self._failure_reason = failure_reason
                self._registration_diagnostics = (
                    dict(registration_diagnostics)
                    if registration_diagnostics is not None
                    else None
                )
                self._solver_diagnostics = solver_diagnostics
                self._phase = SessionPhase.FAILED

    def update_session(self, session: SessionSnapshot) -> None:
        if not isinstance(session, SessionSnapshot):
            raise ValueError("session_must_be_SessionSnapshot")
        with self._lock:
            if self._phase is SessionPhase.IDLE:
                return
            self._phase = session.phase
            command = session.last_request
            if command is None:
                return
            self._last_command = command
            self._active_slot = int(command) >> 4
            if command in PICK_COMMANDS:
                self._active_action = "pick"
            elif command in PLACE_COMMANDS:
                self._active_action = "place"

    def publish_action_diagnostic(
        self,
        diagnostic: ActionExecutionDiagnostic,
    ) -> None:
        if not isinstance(diagnostic, ActionExecutionDiagnostic):
            raise ValueError(
                "diagnostic_must_be_ActionExecutionDiagnostic"
            )
        with self._lock:
            if self._phase is not SessionPhase.IDLE:
                self._action_localization = diagnostic
                self._action_history = self._action_history + (diagnostic,)

    def publish_landing_verification(self, result: object) -> None:
        with self._lock:
            if self._phase is SessionPhase.DONE:
                self._landing_verification = result
                self._generation += 1

    def clear(self) -> None:
        with self._lock:
            self._generation += 1
            self._reset_fields()

    @staticmethod
    def _copy_image(image: np.ndarray | None) -> np.ndarray | None:
        if image is None:
            return None
        return np.ascontiguousarray(image).copy()

    def snapshot(self) -> OfficialTaskSnapshot:
        with self._lock:
            return OfficialTaskSnapshot(
                generation=self._generation,
                phase=self._phase,
                requested_mode=self._requested_mode,
                effective_mode=self._effective_mode,
                detection_frame=self._copy_image(self._detection_frame),
                solution_frame=self._copy_image(self._solution_frame),
                control_plans=self._control_plans,
                active_slot=self._active_slot,
                active_action=self._active_action,
                last_command=self._last_command,
                action_localization=self._action_localization,
                action_history=self._action_history,
                landing_verification=self._landing_verification,
                failure_reason=self._failure_reason,
                registration_diagnostics=(
                    dict(self._registration_diagnostics)
                    if self._registration_diagnostics is not None
                    else None
                ),
                solver_diagnostics=self._solver_diagnostics,
            )
