"""Isolated one-shot planning controller for the browser monitor."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from enum import Enum

import numpy as np

from piece_vision.runtime.board_frame import (
    ControlMovePlan,
    MotionVectorTransform,
)
from piece_vision.runtime.offline_case import FrameSource
from piece_vision.runtime.planner_router import PlannerRouter
from piece_vision.runtime.protocol import PuzzleMode


class PreviewPhase(Enum):
    IDLE = "idle"
    ANALYZING = "analyzing"
    SUCCESS = "success"
    UNIMPLEMENTED = "unimplemented"
    NOT_READY = "not_ready"


@dataclass(frozen=True)
class PreviewSnapshot:
    generation: int
    mode: PuzzleMode | None
    phase: PreviewPhase
    detection_frame: np.ndarray | None
    solution_frame: np.ndarray | None
    control_plans: tuple[ControlMovePlan, ...]
    failure_reason: str | None = None
    registration_diagnostics: dict[str, object] | None = None
    solver_diagnostics: object | None = None


class PreviewController:
    """Run local preview requests without touching the UART session."""

    def __init__(
        self,
        *,
        frame_source: FrameSource,
        planner: PlannerRouter,
        motion_transform: MotionVectorTransform,
    ) -> None:
        if not isinstance(motion_transform, MotionVectorTransform):
            raise ValueError(
                "motion_transform_must_be_MotionVectorTransform"
            )
        self._frame_source = frame_source
        self._planner = planner
        self._motion_transform = motion_transform
        self._condition = threading.Condition(threading.RLock())
        self._generation = 0
        self._mode: PuzzleMode | None = None
        self._phase = PreviewPhase.IDLE
        self._detection_frame: np.ndarray | None = None
        self._solution_frame: np.ndarray | None = None
        self._control_plans: tuple[ControlMovePlan, ...] = ()
        self._failure_reason: str | None = None
        self._registration_diagnostics: dict[str, object] | None = None
        self._solver_diagnostics: object | None = None
        self._pending: tuple[int, PuzzleMode] | None = None
        self._worker_thread: threading.Thread | None = None
        self._stopped = False

    def request_mode(self, mode: PuzzleMode | None) -> None:
        if mode is not None and not isinstance(mode, PuzzleMode):
            raise ValueError("mode_must_be_PuzzleMode_or_None")

        thread_to_start: threading.Thread | None = None
        with self._condition:
            if self._stopped:
                return
            self._generation += 1
            generation = self._generation
            self._mode = mode
            self._detection_frame = None
            self._solution_frame = None
            self._control_plans = ()

            if mode is None:
                self._phase = PreviewPhase.IDLE
                self._pending = None
            else:
                self._phase = PreviewPhase.ANALYZING
                self._pending = (generation, mode)
                if self._worker_thread is None:
                    thread_to_start = threading.Thread(
                        target=self._worker_loop,
                        name="puzzle-preview-planner",
                        daemon=True,
                    )
                    self._worker_thread = thread_to_start
            self._condition.notify_all()

        if thread_to_start is not None:
            thread_to_start.start()

    def _worker_loop(self) -> None:
        while True:
            with self._condition:
                if self._stopped or self._pending is None:
                    self._worker_thread = None
                    self._condition.notify_all()
                    return
                generation, mode = self._pending
                self._pending = None

            phase = PreviewPhase.NOT_READY
            detection_frame: np.ndarray | None = None
            solution_frame: np.ndarray | None = None
            control_plans: tuple[ControlMovePlan, ...] = ()
            failure_reason: str | None = None
            registration_diagnostics: dict[str, object] | None = None
            solver_diagnostics: object | None = None
            try:
                frame_snapshot = self._frame_source.latest(copy_frame=True)
                if frame_snapshot is not None:
                    result = self._planner.plan(mode, frame_snapshot.frame)
                    detection_frame = self._copy_image(
                        result.annotated_frame
                    )
                    solution_frame = self._copy_image(result.solution_frame)
                    failure_reason = result.failure_reason
                    registration_diagnostics = result.registration_diagnostics
                    solver_diagnostics = result.solver_diagnostics
                    if result.success:
                        if result.camera_origin_yellow_mm is None:
                            raise ValueError("camera_origin_unavailable")
                        control_plans = (
                            self._motion_transform.transform_plans(
                                result.plans,
                                camera_origin_yellow_mm=(
                                    result.camera_origin_yellow_mm
                                ),
                            )
                        )
                        phase = PreviewPhase.SUCCESS
                    elif result.failure_reason == "mode_not_implemented":
                        phase = PreviewPhase.UNIMPLEMENTED
            except Exception:
                phase = PreviewPhase.NOT_READY
                detection_frame = None
                solution_frame = None
                control_plans = ()
                failure_reason = "preview_exception"
                registration_diagnostics = None
                solver_diagnostics = None

            with self._condition:
                if (
                    not self._stopped
                    and self._generation == generation
                    and self._mode is mode
                ):
                    self._phase = phase
                    self._detection_frame = detection_frame
                    self._solution_frame = solution_frame
                    self._control_plans = control_plans
                    self._failure_reason = failure_reason
                    self._registration_diagnostics = (
                        dict(registration_diagnostics)
                        if registration_diagnostics is not None
                        else None
                    )
                    self._solver_diagnostics = solver_diagnostics
                self._condition.notify_all()

    @staticmethod
    def _copy_image(image: np.ndarray | None) -> np.ndarray | None:
        if image is None:
            return None
        return np.ascontiguousarray(image).copy()

    def snapshot(self) -> PreviewSnapshot:
        with self._condition:
            return PreviewSnapshot(
                generation=self._generation,
                mode=self._mode,
                phase=self._phase,
                detection_frame=self._copy_image(self._detection_frame),
                solution_frame=self._copy_image(self._solution_frame),
                control_plans=self._control_plans,
                failure_reason=self._failure_reason,
                registration_diagnostics=(
                    dict(self._registration_diagnostics)
                    if self._registration_diagnostics is not None
                    else None
                ),
                solver_diagnostics=self._solver_diagnostics,
            )

    def wait_until_settled(self, timeout_s: float) -> bool:
        try:
            timeout = float(timeout_s)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("timeout_s_must_be_nonnegative") from error
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("timeout_s_must_be_nonnegative")

        deadline = time.monotonic() + timeout
        with self._condition:
            while self._phase is PreviewPhase.ANALYZING:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(remaining)
            return True

    def lock_current_registration(self) -> dict[str, object]:
        lock_registration = getattr(self._planner, "lock_registration", None)
        if not callable(lock_registration):
            return {
                "success": False,
                "failure_reason": "registration_lock_unavailable",
            }
        snapshot = self._frame_source.latest(copy_frame=True)
        if snapshot is None:
            return {
                "success": False,
                "failure_reason": "frame_unavailable",
            }
        registration = lock_registration(snapshot.frame)
        if registration is None:
            return {
                "success": False,
                "failure_reason": "registration_lock_unavailable",
            }
        return {
            "success": bool(registration.success),
            "failure_reason": registration.failure_reason,
            "confidence": float(registration.confidence),
            "diagnostics": (
                dict(registration.diagnostics)
                if registration.diagnostics is not None
                else None
            ),
        }

    def lock_manual_registration(
        self,
        corners_px: object,
        yellow_line_px: object | None = None,
    ) -> dict[str, object]:
        lock_registration = getattr(
            self._planner,
            "lock_registration_corners",
            None,
        )
        if not callable(lock_registration):
            return {
                "success": False,
                "failure_reason": "manual_registration_unavailable",
            }
        snapshot = self._frame_source.latest(copy_frame=True)
        if snapshot is None:
            return {
                "success": False,
                "failure_reason": "frame_unavailable",
            }
        registration = lock_registration(
            snapshot.frame,
            corners_px,
            yellow_line_px=yellow_line_px,
        )
        if registration is None:
            return {
                "success": False,
                "failure_reason": "manual_registration_unavailable",
            }
        return {
            "success": bool(registration.success),
            "failure_reason": registration.failure_reason,
            "confidence": float(registration.confidence),
            "diagnostics": (
                dict(registration.diagnostics)
                if registration.diagnostics is not None
                else None
            ),
        }

    def unlock_registration(self) -> dict[str, object]:
        unlock = getattr(self._planner, "unlock_registration", None)
        if not callable(unlock):
            return {
                "success": False,
                "failure_reason": "registration_lock_unavailable",
            }
        unlock()
        return {"success": True}

    def registration_lock_status(self) -> dict[str, object]:
        status = getattr(self._planner, "registration_lock_status", None)
        if not callable(status):
            return {"locked": False, "available": False}
        payload = dict(status())
        payload["available"] = True
        return payload

    def stop(self) -> None:
        with self._condition:
            if self._stopped and self._worker_thread is None:
                return
            self._stopped = True
            self._generation += 1
            self._pending = None
            thread = self._worker_thread
            self._condition.notify_all()
        if thread is not None and thread is not threading.current_thread():
            thread.join()
        with self._condition:
            self._worker_thread = None
            self._condition.notify_all()
