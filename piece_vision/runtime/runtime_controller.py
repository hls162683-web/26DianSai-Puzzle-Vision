"""Thread-safe orchestration for one complete puzzle planning session."""

from __future__ import annotations

import math
import threading
import time
from datetime import datetime
from dataclasses import dataclass
from typing import Callable

from piece_vision.metric_types import PiecePlacementPlan
from piece_vision.runtime.action_localizer import (
    ActionLocalizationReference,
    ActionLocalizationResult,
    ActionLocalizer,
)
from piece_vision.runtime.board_frame import MotionVectorTransform
from piece_vision.runtime.mode_selection import ModeResolver
from piece_vision.runtime.official_task_monitor import (
    ActionExecutionDiagnostic,
    OfficialTaskMonitor,
)
from piece_vision.runtime.planning_diagnostics import FixedPlanDiagnosticsStore
from piece_vision.runtime.landing_verifier import LandingVerifier
from piece_vision.runtime.offline_case import FrameSource
from piece_vision.runtime.planner_router import PlannerRouter, PlanningResult
from piece_vision.runtime.protocol import (
    CommandCode,
    PICK_COMMANDS,
    PuzzleMode,
    pack_mode_ack,
    pack_pick,
    pack_place,
    pack_ready,
)
from piece_vision.runtime.puzzle_session import (
    PlanRequest,
    PuzzleSession,
    PreparedAction,
    ResponseKind,
    SessionPhase,
    SessionResponse,
)


@dataclass(frozen=True)
class RuntimeSnapshot:
    phase: SessionPhase
    requested_mode: PuzzleMode | None
    effective_mode: PuzzleMode | None
    piece_count: int
    planning_active: bool
    failure_reason: str | None


class RuntimeController:
    """Coordinate commands, asynchronous planning, and cached responses."""

    _FIXED_FRAME_ATTEMPTS = 6
    _FIXED_FRAME_BUDGET_S = 0.30
    _FIXED_FRAME_POLL_S = 0.01
    _REGISTRATION_FRAME_ATTEMPTS = 6
    _REGISTRATION_FRAME_BUDGET_S = 0.30

    def __init__(
        self,
        *,
        frame_source: FrameSource,
        planner: PlannerRouter,
        motion_transform: MotionVectorTransform,
        session: PuzzleSession,
        mode_resolver: ModeResolver,
        send_packet: Callable[[bytes], None],
        official_monitor: OfficialTaskMonitor | None = None,
        action_localizer: ActionLocalizer | None = None,
        landing_verifier: LandingVerifier | None = None,
        planning_diagnostics_store: FixedPlanDiagnosticsStore | None = None,
    ) -> None:
        if not callable(send_packet):
            raise ValueError("send_packet_must_be_callable")
        self._frame_source = frame_source
        self._planner = planner
        self._motion_transform = motion_transform
        self._session = session
        self._mode_resolver = mode_resolver
        self._send_packet = send_packet
        self._official_monitor = official_monitor
        self._action_localizer = action_localizer
        self._landing_verifier = landing_verifier
        self._planning_diagnostics_store = planning_diagnostics_store
        self._action_reference: ActionLocalizationReference | object | None = (
            None
        )
        self._absolute_plans: tuple[PiecePlacementPlan, ...] = ()
        self._initial_camera_origin_yellow_mm: tuple[float, float] | None = None
        self._landing_calibration = None
        self._landing_observations = ()
        self._landing_mode: PuzzleMode | None = None
        self._completed_validation_retained = False
        self._condition = threading.Condition(threading.RLock())
        self._planning_thread: threading.Thread | None = None
        self._planning_active = False
        self._stopped = False

    def handle_command(self, command: CommandCode) -> None:
        if not isinstance(command, CommandCode):
            raise ValueError("command_must_be_CommandCode")
        if command is CommandCode.IDLE:
            self._handle_idle()
            return
        if command in (
            CommandCode.FIXED_FOUR,
            CommandCode.UNKNOWN_WHITE,
            CommandCode.UNKNOWN_POKER,
        ):
            self._handle_mode(PuzzleMode(int(command)))
            return
        self._handle_action(command)

    def _handle_idle(self) -> None:
        with self._condition:
            if self._stopped:
                return
            phase = self._session.snapshot().phase
            if phase is SessionPhase.DONE:
                self._session.reset()
                self._action_reference = None
                self._completed_validation_retained = True
                self._condition.notify_all()
                return
            if phase is SessionPhase.IDLE and self._completed_validation_retained:
                return
            if phase in (SessionPhase.IDLE, SessionPhase.FAILED):
                if self._official_monitor is not None:
                    self._official_monitor.clear()
                self._completed_validation_retained = False
                self._session.reset()
                self._action_reference = None
                self._absolute_plans = ()
                self._initial_camera_origin_yellow_mm = None
                self._landing_calibration = None
                self._landing_observations = ()
                self._landing_mode = None
                self._condition.notify_all()
            elif self._official_monitor is not None:
                self._official_monitor.clear()

    def _handle_mode(self, requested_mode: PuzzleMode) -> None:
        planning_thread: threading.Thread | None = None
        with self._condition:
            if self._stopped:
                return
            snapshot = self._session.snapshot()
            if snapshot.phase is not SessionPhase.IDLE:
                if snapshot.requested_mode is not requested_mode:
                    return
                ack_packet = pack_mode_ack(requested_mode)
            else:
                self._action_reference = None
                self._absolute_plans = ()
                self._initial_camera_origin_yellow_mm = None
                self._landing_calibration = None
                self._landing_observations = ()
                self._landing_mode = None
                self._completed_validation_retained = False
                self._mode_resolver.set_stm32_mode(requested_mode)
                effective_mode = self._mode_resolver.effective_mode(
                    requested_mode
                )
                request = self._session.request_mode(
                    requested_mode,
                    effective_mode,
                )
                if not isinstance(request, PlanRequest):
                    return
                if self._official_monitor is not None:
                    self._official_monitor.begin(
                        requested_mode,
                        effective_mode,
                    )
                self._planning_active = True
                planning_thread = threading.Thread(
                    target=self._planning_worker,
                    args=(request,),
                    name="puzzle-runtime-planner",
                    daemon=True,
                )
                self._planning_thread = planning_thread
                ack_packet = pack_mode_ack(requested_mode)
                self._condition.notify_all()

        self._send_packet(ack_packet)
        if planning_thread is not None:
            planning_thread.start()

    def _planning_worker(self, request: PlanRequest) -> None:
        ready_packet: bytes | None = None
        failure_reason: str | None = None
        detection_frame = None
        solution_frame = None
        registration_diagnostics = None
        solver_diagnostics = None
        action_reference = None
        absolute_plans: tuple[PiecePlacementPlan, ...] = ()
        try:
            selected = self._select_planning_result(request)
            if selected is None:
                failure_reason = "frame_unavailable"
            else:
                snapshot, result = selected
                detection_frame = result.annotated_frame
                solution_frame = result.solution_frame
                registration_diagnostics = result.registration_diagnostics
                solver_diagnostics = result.solver_diagnostics
                if not result.success:
                    failure_reason = (
                        result.failure_reason or "planning_failed"
                    )
                elif result.camera_origin_yellow_mm is None:
                    failure_reason = "camera_origin_unavailable"
                else:
                    absolute_plans = tuple(result.plans)
                    control_plans = self._motion_transform.transform_plans(
                        result.plans,
                        camera_origin_yellow_mm=(
                            result.camera_origin_yellow_mm
                        ),
                    )
                    self._append_fixed_plan_diagnostic(
                        request=request,
                        frame_id=snapshot.frame_id,
                        result=result,
                        control_plans=control_plans,
                    )
                    if (
                        self._action_localizer is not None
                        and result.active_calibration is not None
                    ):
                        try:
                            action_reference = self._action_localizer.freeze(
                                snapshot.frame,
                                result.active_calibration,
                                self._motion_transform.frame.yellow_origin_x_a4_mm,
                            )
                        except Exception:
                            action_reference = None
                    with self._condition:
                        self._absolute_plans = absolute_plans
                        self._initial_camera_origin_yellow_mm = (
                            result.camera_origin_yellow_mm
                        )
                        self._action_reference = action_reference
                        self._landing_calibration = result.active_calibration
                        self._landing_observations = tuple(result.observations)
                        self._landing_mode = request.effective_mode
                        ready = self._session.install_plans(control_plans)
                        if self._official_monitor is not None:
                            self._official_monitor.publish_plan(
                                detection_frame=result.annotated_frame,
                                solution_frame=result.solution_frame,
                                control_plans=control_plans,
                                registration_diagnostics=(
                                    registration_diagnostics
                                ),
                                solver_diagnostics=solver_diagnostics,
                            )
                        ready_packet = pack_ready(ready.piece_count)
        except Exception as error:
            failure_reason = (
                f"planning_exception:{type(error).__name__}"
            )

        with self._condition:
            if failure_reason is not None:
                self._absolute_plans = ()
                self._initial_camera_origin_yellow_mm = None
                self._action_reference = None
                self._landing_calibration = None
                self._landing_observations = ()
                self._landing_mode = None
                self._completed_validation_retained = False
                if self._session.snapshot().phase is SessionPhase.PLANNING:
                    self._session.fail_planning(failure_reason)
                if self._official_monitor is not None:
                    self._official_monitor.publish_failure(
                        detection_frame=detection_frame,
                        solution_frame=solution_frame,
                        failure_reason=failure_reason,
                        registration_diagnostics=(
                            registration_diagnostics
                            if "registration_diagnostics" in locals()
                            else None
                        ),
                        solver_diagnostics=(
                            solver_diagnostics
                            if "solver_diagnostics" in locals()
                            else None
                        ),
                    )
                ready_packet = None
            self._planning_active = False
            self._condition.notify_all()

        if ready_packet is not None:
            self._send_packet(ready_packet)

    def _append_fixed_plan_diagnostic(
        self,
        *,
        request: PlanRequest,
        frame_id: int,
        result,
        control_plans,
    ) -> None:
        """Record a successful fixed plan without affecting runtime behavior."""
        store = self._planning_diagnostics_store
        if store is None or request.effective_mode is not PuzzleMode.FIXED_FOUR:
            return
        corners = None
        calibration = result.active_calibration
        if calibration is not None:
            raw_corners = getattr(
                calibration.plane_mapping,
                "raw_image_corners_px",
                None,
            )
            if raw_corners is not None:
                corners = [
                    [float(point[0]), float(point[1])]
                    for point in raw_corners
                ]
        record = {
            "captured_at": datetime.now().astimezone().isoformat(
                timespec="seconds"
            ),
            "frame_id": int(frame_id),
            "camera_origin_yellow_mm": list(
                result.camera_origin_yellow_mm
            ),
            "a4_corners_px": corners,
            "plans": [
                {
                    "slot": slot,
                    "instance_id": absolute.instance_id,
                    "template_id": absolute.template_id,
                    "current_centroid_mm": list(
                        absolute.current_centroid_mm
                    ),
                    "pick_grip_mm": list(absolute.pick_grip_mm),
                    "place_grip_mm": list(absolute.place_grip_mm),
                    "delta_theta_deg": absolute.delta_theta_deg,
                    "fit_rms_mm": absolute.fit_rms_mm,
                    "pick_delta_mm": list(control.pick_delta_mm),
                    "place_delta_mm": list(control.place_delta_mm),
                }
                for slot, (absolute, control) in enumerate(
                    zip(result.plans, control_plans),
                    start=1,
                )
            ],
        }
        try:
            store.append(record)
        except (OSError, ValueError):
            # Diagnostics must never prevent the actual prepared plan.
            return

    def _select_planning_result(self, request: PlanRequest):
        """Freeze one high-confidence A4 registration for this task."""
        snapshot = self._frame_source.latest(copy_frame=True)
        if snapshot is None:
            return None
        registration_choice = self._select_registration(snapshot)
        if registration_choice is not None:
            snapshot, registration = registration_choice
            if isinstance(registration, PlanningResult):
                return snapshot, registration
            result = self._planner.plan(
                request.effective_mode,
                snapshot.frame,
                registration=registration,
            )
            return snapshot, result

        result = self._planner.plan(request.effective_mode, snapshot.frame)
        if request.effective_mode is not PuzzleMode.FIXED_FOUR:
            return snapshot, result

        best_snapshot = snapshot
        best_result = result
        best_score = self._successful_fit_score(result)
        last_frame_id = snapshot.frame_id
        deadline = time.monotonic() + self._FIXED_FRAME_BUDGET_S
        attempts = 1
        while attempts < self._FIXED_FRAME_ATTEMPTS:
            if time.monotonic() >= deadline:
                break
            next_snapshot = self._frame_source.latest(copy_frame=True)
            if next_snapshot is None:
                break
            if next_snapshot.frame_id == last_frame_id:
                time.sleep(self._FIXED_FRAME_POLL_S)
                continue
            last_frame_id = next_snapshot.frame_id
            attempts += 1
            next_result = self._planner.plan(
                request.effective_mode,
                next_snapshot.frame,
            )
            next_score = self._successful_fit_score(next_result)
            if next_score is not None and (
                best_score is None or next_score < best_score
            ):
                best_snapshot = next_snapshot
                best_result = next_result
                best_score = next_score
            elif best_score is None:
                best_snapshot = next_snapshot
                best_result = next_result
        return best_snapshot, best_result

    def _select_registration(self, initial_snapshot):
        register_frame = getattr(self._planner, "register_frame", None)
        if not callable(register_frame):
            return None
        best = None
        best_failure = None
        seen_frame_ids = set()
        deadline = time.monotonic() + self._REGISTRATION_FRAME_BUDGET_S
        while (
            len(seen_frame_ids) < self._REGISTRATION_FRAME_ATTEMPTS
            and time.monotonic() < deadline
        ):
            snapshot = (
                initial_snapshot
                if not seen_frame_ids
                else self._frame_source.latest(copy_frame=True)
            )
            if snapshot is None:
                time.sleep(self._FIXED_FRAME_POLL_S)
                continue
            if snapshot.frame_id in seen_frame_ids:
                time.sleep(self._FIXED_FRAME_POLL_S)
                continue
            seen_frame_ids.add(snapshot.frame_id)
            registration = register_frame(snapshot.frame)
            if registration is None:
                return None
            if registration.success:
                candidate = (float(registration.confidence), snapshot, registration)
                if best is None or candidate[0] > best[0]:
                    best = candidate
            else:
                best_failure = registration
        if best is not None:
            _, snapshot, registration = best
            return snapshot, registration
        if best_failure is None:
            return None
        failure = PlanningResult.failure(
            "board_registration_failed",
            registration_diagnostics=best_failure.diagnostics,
        )
        return initial_snapshot, failure

    @staticmethod
    def _successful_fit_score(result) -> float | None:
        if not result.success or not result.plans:
            return None
        scores = [float(plan.fit_rms_mm) for plan in result.plans]
        if not all(math.isfinite(score) and score >= 0.0 for score in scores):
            return None
        return sum(scores)

    def _handle_action(self, command: CommandCode) -> None:
        prepared: PreparedAction | None
        with self._condition:
            if self._stopped:
                return
            prepared = self._session.prepare_action(command)
            if prepared is None:
                return
            if prepared.repeated:
                packet = self._encode_response(prepared.nominal_response)
                self._condition.notify_all()
                response = None
            else:
                packet = None

        if packet is not None:
            self._send_packet(packet)
            return

        response = prepared.nominal_response
        started = time.monotonic()
        method = "initial"
        failure_reason = None
        localized: ActionLocalizationResult | None = None
        if prepared.request_position > 0:
            method = "nominal_fallback"
            localized = self._localize_action()
            if (
                localized is not None
                and localized.success
                and localized.camera_origin_yellow_mm is not None
            ):
                response = self._dynamic_response(prepared, localized)
                method = "dynamic"
            elif localized is not None:
                failure_reason = (
                    localized.failure_reason
                    or "action_localization_failed"
                )
            elif (
                self._action_localizer is None
                or self._action_reference is None
            ):
                failure_reason = "action_reference_unavailable"
            else:
                failure_reason = "action_frame_unavailable"

        with self._condition:
            if self._stopped:
                return
            try:
                response = self._session.commit_action(prepared, response)
            except ValueError:
                return
            if self._official_monitor is not None:
                self._official_monitor.publish_action_diagnostic(
                    ActionExecutionDiagnostic(
                        method=method,
                        command=prepared.request_code,
                        frame_id=(
                            localized.frame_id
                            if localized is not None
                            else None
                        ),
                        translation_px=(
                            localized.translation_px
                            if localized is not None
                            else None
                        ),
                        camera_origin_yellow_mm=(
                            localized.camera_origin_yellow_mm
                            if (
                                localized is not None
                                and localized.camera_origin_yellow_mm
                                is not None
                            )
                            else self._initial_camera_origin_yellow_mm
                        ),
                        sent_delta_mm=response.move_delta_mm,
                        elapsed_ms=(
                            time.monotonic() - started
                        )
                        * 1000.0,
                        failure_reason=failure_reason,
                        target_a4_mm=self._action_target(prepared),
                    )
                )
                self._official_monitor.update_session(
                    self._session.snapshot()
                )
            packet = self._encode_response(response)
            self._condition.notify_all()
        self._send_packet(packet)

    def _localize_action(self) -> ActionLocalizationResult | None:
        if self._action_localizer is None or self._action_reference is None:
            return None
        deadline = time.monotonic() + 0.150
        seen_frame_ids: set[int] = set()
        last_result: ActionLocalizationResult | None = None
        while len(seen_frame_ids) < 3 and time.monotonic() < deadline:
            snapshot = self._frame_source.latest(copy_frame=True)
            if snapshot is None:
                time.sleep(0.005)
                continue
            if snapshot.frame_id in seen_frame_ids:
                time.sleep(0.005)
                continue
            seen_frame_ids.add(snapshot.frame_id)
            try:
                last_result = self._action_localizer.localize(
                    self._action_reference,
                    snapshot.frame,
                    frame_id=snapshot.frame_id,
                )
            except Exception:
                last_result = None
            if last_result is not None and last_result.success:
                return last_result
        return last_result

    def _dynamic_response(
        self,
        prepared: PreparedAction,
        localized: ActionLocalizationResult,
    ) -> SessionResponse:
        if (
            prepared.plan_index >= len(self._absolute_plans)
            or localized.camera_origin_yellow_mm is None
        ):
            return prepared.nominal_response
        plan = self._absolute_plans[prepared.plan_index]
        target = (
            plan.pick_grip_mm
            if prepared.request_code in PICK_COMMANDS
            else plan.place_grip_mm
        )
        delta = self._motion_transform.target_to_delta(
            target,
            camera_origin_yellow_mm=localized.camera_origin_yellow_mm,
        )
        return SessionResponse(
            kind=prepared.nominal_response.kind,
            request_code=prepared.request_code,
            move_delta_mm=delta,
            delta_theta_deg=prepared.nominal_response.delta_theta_deg,
        )

    def verify_landing(self) -> bool:
        """Start one non-solving right-board check after the final placement."""
        with self._condition:
            if (
                self._stopped
                or self._landing_verifier is None
                or self._session.snapshot().phase
                not in (SessionPhase.DONE, SessionPhase.IDLE)
                or (
                    self._session.snapshot().phase is SessionPhase.IDLE
                    and not self._completed_validation_retained
                )
                or self._landing_calibration is None
                or self._landing_mode is None
                or not self._landing_observations
                or not self._absolute_plans
            ):
                return False
            calibration = self._landing_calibration
            observations = self._landing_observations
            plans = self._absolute_plans
            mode = self._landing_mode
        snapshot = self._frame_source.latest(copy_frame=True)
        if snapshot is None:
            return False
        thread = threading.Thread(
            target=self._landing_worker,
            args=(snapshot.frame, calibration, observations, plans, mode),
            name="puzzle-landing-verifier",
            daemon=True,
        )
        thread.start()
        return True

    def _landing_worker(self, frame, calibration, observations, plans, mode) -> None:
        assert self._landing_verifier is not None
        result = self._landing_verifier.verify(
            frame,
            calibration=calibration,
            expected_observations=observations,
            plans=plans,
            mode=mode,
        )
        if self._official_monitor is not None:
            self._official_monitor.publish_landing_verification(result)

    def _action_target(
        self,
        prepared: PreparedAction,
    ) -> tuple[float, float] | None:
        if prepared.plan_index >= len(self._absolute_plans):
            return None
        plan = self._absolute_plans[prepared.plan_index]
        return (
            plan.pick_grip_mm
            if prepared.request_code in PICK_COMMANDS
            else plan.place_grip_mm
        )

    @staticmethod
    def _encode_response(response: SessionResponse) -> bytes:
        if (
            response.kind is ResponseKind.PICK
            and response.request_code is not None
            and response.move_delta_mm is not None
            and response.delta_theta_deg is not None
        ):
            return pack_pick(
                response.request_code,
                response.move_delta_mm,
                response.delta_theta_deg,
            )
        if (
            response.kind is ResponseKind.PLACE
            and response.request_code is not None
            and response.move_delta_mm is not None
        ):
            return pack_place(
                response.request_code,
                response.move_delta_mm,
            )
        raise RuntimeError("invalid_session_response")

    def snapshot(self) -> RuntimeSnapshot:
        with self._condition:
            session = self._session.snapshot()
            return RuntimeSnapshot(
                phase=session.phase,
                requested_mode=session.requested_mode,
                effective_mode=session.effective_mode,
                piece_count=len(session.plans),
                planning_active=self._planning_active,
                failure_reason=session.last_failure,
            )

    def wait_until_settled(self, timeout_s: float) -> bool:
        try:
            timeout = float(timeout_s)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("timeout_s_must_be_nonnegative") from error
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout_s_must_be_nonnegative")
        deadline = time.monotonic() + timeout
        settled_phases = {
            SessionPhase.IDLE,
            SessionPhase.READY,
            SessionPhase.DONE,
            SessionPhase.FAILED,
        }
        with self._condition:
            while (
                self._planning_active
                or self._session.snapshot().phase not in settled_phases
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True

    def stop(self) -> None:
        with self._condition:
            self._stopped = True
            thread = self._planning_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()
        with self._condition:
            self._planning_active = False
            self._condition.notify_all()
