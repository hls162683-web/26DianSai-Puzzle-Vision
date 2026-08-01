"""Pure codec for the approved 2026 puzzle UART V2 protocol."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from enum import IntEnum


FRAME_HEAD = 0x66
FRAME_TAIL = 0x77
READY_MESSAGE_TYPE = 0x99


class CommandCode(IntEnum):
    IDLE = 0x00
    FIXED_FOUR = 0x01
    UNKNOWN_WHITE = 0x02
    UNKNOWN_POKER = 0x03
    PICK_1 = 0x11
    PLACE_1 = 0x12
    PICK_2 = 0x21
    PLACE_2 = 0x22
    PICK_3 = 0x31
    PLACE_3 = 0x32
    PICK_4 = 0x41
    PLACE_4 = 0x42


class PuzzleMode(IntEnum):
    FIXED_FOUR = 0x01
    UNKNOWN_WHITE = 0x02
    UNKNOWN_POKER = 0x03


PICK_COMMANDS = frozenset(
    (
        CommandCode.PICK_1,
        CommandCode.PICK_2,
        CommandCode.PICK_3,
        CommandCode.PICK_4,
    )
)
PLACE_COMMANDS = frozenset(
    (
        CommandCode.PLACE_1,
        CommandCode.PLACE_2,
        CommandCode.PLACE_3,
        CommandCode.PLACE_4,
    )
)


class VisionMessageKind(Enum):
    MODE_ACK = "mode_ack"
    READY = "ready"
    PICK = "pick"
    PLACE = "place"


@dataclass(frozen=True)
class VisionResponse:
    kind: VisionMessageKind
    message_type: int
    piece_count: int | None = None
    delta_xy_mm: tuple[float, float] | None = None
    delta_theta_deg: float | None = None
    raw_packet: bytes = b""


def checksum(data: bytes) -> int:
    return sum(data) & 0xFF


class CommandStreamParser:
    """Recover four-byte STM32 commands from an arbitrary byte stream."""

    def __init__(self) -> None:
        self._buffer = bytearray()

    def feed(self, chunk: bytes) -> list[CommandCode]:
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise TypeError("chunk_must_be_bytes")
        self._buffer.extend(chunk)
        commands: list[CommandCode] = []

        while True:
            try:
                head_index = self._buffer.index(FRAME_HEAD)
            except ValueError:
                self._buffer.clear()
                break

            if head_index:
                del self._buffer[:head_index]
            if len(self._buffer) < 4:
                break

            candidate = self._buffer[:4]
            command_byte = candidate[1]
            valid = (
                candidate[3] == FRAME_TAIL
                and candidate[2] == checksum(bytes((command_byte,)))
            )
            if valid:
                try:
                    command = CommandCode(command_byte)
                except ValueError:
                    valid = False

            if valid:
                commands.append(command)
                del self._buffer[:4]
            else:
                del self._buffer[0]

        return commands


class VisionResponseStreamParser:
    """Recover and decode visual responses from an arbitrary byte stream."""

    _LENGTHS = {
        int(PuzzleMode.FIXED_FOUR): 4,
        int(PuzzleMode.UNKNOWN_WHITE): 4,
        int(PuzzleMode.UNKNOWN_POKER): 4,
        READY_MESSAGE_TYPE: 5,
        **{int(command): 10 for command in PICK_COMMANDS},
        **{int(command): 8 for command in PLACE_COMMANDS},
    }

    def __init__(self) -> None:
        self._buffer = bytearray()

    def feed(self, chunk: bytes) -> list[VisionResponse]:
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            raise TypeError("chunk_must_be_bytes")
        self._buffer.extend(chunk)
        responses: list[VisionResponse] = []

        while True:
            try:
                head_index = self._buffer.index(FRAME_HEAD)
            except ValueError:
                self._buffer.clear()
                break

            if head_index:
                del self._buffer[:head_index]
            if len(self._buffer) < 2:
                break

            message_type = self._buffer[1]
            packet_length = self._LENGTHS.get(message_type)
            if packet_length is None:
                del self._buffer[0]
                continue
            if len(self._buffer) < packet_length:
                break

            packet = bytes(self._buffer[:packet_length])
            body = packet[1:-2]
            if (
                packet[-1] != FRAME_TAIL
                or packet[-2] != checksum(body)
            ):
                del self._buffer[0]
                continue

            response = self._decode(packet)
            if response is None:
                del self._buffer[0]
                continue
            responses.append(response)
            del self._buffer[:packet_length]

        return responses

    @staticmethod
    def _decode(packet: bytes) -> VisionResponse | None:
        message_type = packet[1]
        if message_type in (
            int(PuzzleMode.FIXED_FOUR),
            int(PuzzleMode.UNKNOWN_WHITE),
            int(PuzzleMode.UNKNOWN_POKER),
        ):
            return VisionResponse(
                kind=VisionMessageKind.MODE_ACK,
                message_type=message_type,
                raw_packet=packet,
            )
        if message_type == READY_MESSAGE_TYPE:
            piece_count = packet[2]
            if not 1 <= piece_count <= 4:
                return None
            return VisionResponse(
                kind=VisionMessageKind.READY,
                message_type=message_type,
                piece_count=piece_count,
                raw_packet=packet,
            )

        x_raw = int.from_bytes(packet[2:4], "big", signed=True)
        y_raw = int.from_bytes(packet[4:6], "big", signed=True)
        delta_xy_mm = (x_raw / 10.0, y_raw / 10.0)
        if message_type in {int(command) for command in PICK_COMMANDS}:
            theta_raw = int.from_bytes(packet[6:8], "big", signed=True)
            return VisionResponse(
                kind=VisionMessageKind.PICK,
                message_type=message_type,
                delta_xy_mm=delta_xy_mm,
                delta_theta_deg=theta_raw / 10.0,
                raw_packet=packet,
            )
        if message_type in {int(command) for command in PLACE_COMMANDS}:
            return VisionResponse(
                kind=VisionMessageKind.PLACE,
                message_type=message_type,
                delta_xy_mm=delta_xy_mm,
                raw_packet=packet,
            )
        return None


def _finite_float(value: object, *, field: str) -> float:
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{field}_must_be_numeric") from error
    if not math.isfinite(converted):
        raise ValueError(f"{field}_must_be_finite")
    return converted


def _xy_pair(values: object) -> tuple[object, object]:
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError("xy_mm_must_have_two_values")
    try:
        pair = tuple(values)  # type: ignore[arg-type]
    except TypeError as error:
        raise ValueError("xy_mm_must_have_two_values") from error
    if len(pair) != 2:
        raise ValueError("xy_mm_must_have_two_values")
    return pair[0], pair[1]


def _i16_tenth_mm(value_mm: object, *, axis: str) -> int:
    value = _finite_float(value_mm, field=f"{axis}_mm")
    raw = int(round(value * 10.0))
    if not -32768 <= raw <= 32767:
        raise ValueError(f"{axis}_mm_out_of_range")
    return raw


def _i16_tenth_deg(value_deg: object) -> int:
    value = _finite_float(value_deg, field="delta_theta_deg")
    if not -180.0 <= value < 180.0:
        raise ValueError("delta_theta_deg_out_of_range")
    raw = int(round(value * 10.0))
    if not -1800 <= raw < 1800:
        raise ValueError("delta_theta_deg_out_of_range")
    return raw


def _i16_bytes(value: int) -> bytes:
    return value.to_bytes(2, "big", signed=True)


def _pack(message_type: int, payload: bytes = b"") -> bytes:
    body = bytes((message_type,)) + payload
    return bytes((FRAME_HEAD,)) + body + bytes((checksum(body), FRAME_TAIL))


def pack_mode_ack(mode: PuzzleMode) -> bytes:
    if not isinstance(mode, PuzzleMode):
        raise ValueError("mode_must_be_PuzzleMode")
    return _pack(int(mode))


def pack_ready(piece_count: int) -> bytes:
    if type(piece_count) is not int or not 1 <= piece_count <= 4:
        raise ValueError("piece_count_must_be_in_range_1_to_4")
    return _pack(READY_MESSAGE_TYPE, bytes((piece_count,)))


def pack_pick(
    request_code: CommandCode,
    delta_xy_mm: tuple[float, float],
    delta_theta_deg: float,
) -> bytes:
    if request_code not in PICK_COMMANDS:
        raise ValueError("request_code_must_be_pick_slot")
    x_value, y_value = _xy_pair(delta_xy_mm)
    payload = (
        _i16_bytes(_i16_tenth_mm(x_value, axis="x"))
        + _i16_bytes(_i16_tenth_mm(y_value, axis="y"))
        + _i16_bytes(_i16_tenth_deg(delta_theta_deg))
    )
    return _pack(int(request_code), payload)


def pack_place(
    request_code: CommandCode,
    delta_xy_mm: tuple[float, float],
) -> bytes:
    if request_code not in PLACE_COMMANDS:
        raise ValueError("request_code_must_be_place_slot")
    x_value, y_value = _xy_pair(delta_xy_mm)
    payload = (
        _i16_bytes(_i16_tenth_mm(x_value, axis="x"))
        + _i16_bytes(_i16_tenth_mm(y_value, axis="y"))
    )
    return _pack(int(request_code), payload)
