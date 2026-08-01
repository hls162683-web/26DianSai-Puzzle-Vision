"""In-process STM32 simulator that advances only from UART response bytes."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from piece_vision.runtime.protocol import (
    FRAME_HEAD,
    FRAME_TAIL,
    CommandCode,
    PuzzleMode,
    VisionMessageKind,
    VisionResponse,
    VisionResponseStreamParser,
    checksum,
)


class TraceDirection(Enum):
    STM32_TX = "STM32_TX"
    VISION_TX = "VISION_TX"


@dataclass(frozen=True)
class ProtocolTraceEntry:
    sequence: int
    direction: TraceDirection
    packet: bytes
    monotonic_s: float


@dataclass(frozen=True)
class MockRunResult:
    success: bool
    mode: PuzzleMode
    piece_count: int | None
    responses: tuple[VisionResponse, ...]
    trace: tuple[ProtocolTraceEntry, ...]
    failure_reason: str | None
    elapsed_s: float


PICK_SLOTS = (
    CommandCode.PICK_1,
    CommandCode.PICK_2,
    CommandCode.PICK_3,
    CommandCode.PICK_4,
)
PLACE_SLOTS = (
    CommandCode.PLACE_1,
    CommandCode.PLACE_2,
    CommandCode.PLACE_3,
    CommandCode.PLACE_4,
)


def _positive_timeout(value: object, field: str) -> float:
    try:
        timeout = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{field}_must_be_positive") from error
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"{field}_must_be_positive")
    return timeout


class MockStm32:
    """Run the approved normal MCU request sequence over complete packets."""

    def __init__(
        self,
        *,
        deliver_command_bytes: Callable[[bytes], None],
        ack_timeout_s: float = 1.0,
        ready_timeout_s: float = 30.0,
        action_timeout_s: float = 1.0,
    ) -> None:
        if not callable(deliver_command_bytes):
            raise ValueError("deliver_command_bytes_must_be_callable")
        self._deliver_command_bytes = deliver_command_bytes
        self._ack_timeout_s = _positive_timeout(
            ack_timeout_s,
            "ack_timeout_s",
        )
        self._ready_timeout_s = _positive_timeout(
            ready_timeout_s,
            "ready_timeout_s",
        )
        self._action_timeout_s = _positive_timeout(
            action_timeout_s,
            "action_timeout_s",
        )
        self._parser = VisionResponseStreamParser()
        self._condition = threading.Condition()
        self._pending: list[VisionResponse] = []
        self._responses: list[VisionResponse] = []
        self._trace: list[ProtocolTraceEntry] = []
        self._next_sequence = 0
        self._running = False

    def receive_visual_bytes(self, packet: bytes) -> None:
        with self._condition:
            responses = self._parser.feed(packet)
            for response in responses:
                self._record_locked(
                    TraceDirection.VISION_TX,
                    response.raw_packet,
                )
                self._pending.append(response)
                self._responses.append(response)
            if responses:
                self._condition.notify_all()

    def run(self, mode: PuzzleMode) -> MockRunResult:
        if not isinstance(mode, PuzzleMode):
            raise ValueError("mode_must_be_PuzzleMode")
        with self._condition:
            if self._running or self._trace or self._responses:
                raise RuntimeError("mock_stm32_is_single_use")
            self._running = True
        started = time.monotonic()
        piece_count: int | None = None

        self._send_command(CommandCode(int(mode)))
        ack = self._wait_response(self._ack_timeout_s)
        if ack is None:
            return self._finish_failure(
                mode,
                piece_count,
                "ack_timeout",
                started,
            )
        if (
            ack.kind is not VisionMessageKind.MODE_ACK
            or ack.message_type != int(mode)
        ):
            return self._finish_failure(
                mode,
                piece_count,
                "unexpected_response_for_ack",
                started,
            )

        ready = self._wait_for_ready(mode)
        if ready is None:
            return self._finish_failure(
                mode,
                piece_count,
                "ready_timeout",
                started,
            )
        if ready.kind is not VisionMessageKind.READY:
            return self._finish_failure(
                mode,
                piece_count,
                "unexpected_response_for_ready",
                started,
            )
        piece_count = ready.piece_count
        if piece_count is None:
            return self._finish_failure(
                mode,
                piece_count,
                "ready_missing_piece_count",
                started,
            )

        for index in range(piece_count):
            pick_command = PICK_SLOTS[index]
            self._send_command(pick_command)
            pick = self._wait_response(self._action_timeout_s)
            if (
                pick is None
                or pick.kind is not VisionMessageKind.PICK
                or pick.message_type != int(pick_command)
                or pick.delta_xy_mm is None
                or pick.delta_theta_deg is None
            ):
                reason = (
                    f"{pick_command.name.lower()}_timeout"
                    if pick is None
                    else f"unexpected_response_for_{pick_command.name.lower()}"
                )
                return self._finish_failure(
                    mode,
                    piece_count,
                    reason,
                    started,
                )

            place_command = PLACE_SLOTS[index]
            self._send_command(place_command)
            place = self._wait_response(self._action_timeout_s)
            if (
                place is None
                or place.kind is not VisionMessageKind.PLACE
                or place.message_type != int(place_command)
                or place.delta_xy_mm is None
                or place.delta_theta_deg is not None
            ):
                reason = (
                    f"{place_command.name.lower()}_timeout"
                    if place is None
                    else (
                        "unexpected_response_for_"
                        f"{place_command.name.lower()}"
                    )
                )
                return self._finish_failure(
                    mode,
                    piece_count,
                    reason,
                    started,
                )

        self._send_command(CommandCode.IDLE)
        return self._finish(
            success=True,
            mode=mode,
            piece_count=piece_count,
            failure_reason=None,
            started=started,
        )

    def _wait_for_ready(
        self,
        mode: PuzzleMode,
    ) -> VisionResponse | None:
        deadline = time.monotonic() + self._ready_timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            response = self._wait_response(remaining)
            if response is None:
                return None
            if (
                response.kind is VisionMessageKind.MODE_ACK
                and response.message_type == int(mode)
            ):
                continue
            return response

    def _wait_response(self, timeout_s: float) -> VisionResponse | None:
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while not self._pending:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)
            return self._pending.pop(0)

    def _send_command(self, command: CommandCode) -> None:
        packet = bytes(
            (
                FRAME_HEAD,
                int(command),
                checksum(bytes((int(command),))),
                FRAME_TAIL,
            )
        )
        with self._condition:
            self._record_locked(TraceDirection.STM32_TX, packet)
        self._deliver_command_bytes(packet)

    def _record_locked(
        self,
        direction: TraceDirection,
        packet: bytes,
    ) -> None:
        self._trace.append(
            ProtocolTraceEntry(
                sequence=self._next_sequence,
                direction=direction,
                packet=bytes(packet),
                monotonic_s=time.monotonic(),
            )
        )
        self._next_sequence += 1

    def _finish_failure(
        self,
        mode: PuzzleMode,
        piece_count: int | None,
        reason: str,
        started: float,
    ) -> MockRunResult:
        return self._finish(
            success=False,
            mode=mode,
            piece_count=piece_count,
            failure_reason=reason,
            started=started,
        )

    def _finish(
        self,
        *,
        success: bool,
        mode: PuzzleMode,
        piece_count: int | None,
        failure_reason: str | None,
        started: float,
    ) -> MockRunResult:
        with self._condition:
            self._running = False
            return MockRunResult(
                success=success,
                mode=mode,
                piece_count=piece_count,
                responses=tuple(self._responses),
                trace=tuple(self._trace),
                failure_reason=failure_reason,
                elapsed_s=time.monotonic() - started,
            )
