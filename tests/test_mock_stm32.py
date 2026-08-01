from piece_vision.runtime.mock_stm32 import MockStm32, TraceDirection
from piece_vision.runtime.protocol import (
    CommandCode,
    CommandStreamParser,
    PuzzleMode,
)


def build_scripted_mock(response_packets, **timeout_overrides):
    command_parser = CommandStreamParser()
    received_commands = []
    holder = {}

    def deliver(packet):
        commands = command_parser.feed(packet)
        received_commands.extend(commands)
        for command in commands:
            response = response_packets.get(command)
            if response is not None:
                chunks = response if isinstance(response, tuple) else (response,)
                for chunk in chunks:
                    holder["mock"].receive_visual_bytes(chunk)

    mock = MockStm32(
        deliver_command_bytes=deliver,
        ack_timeout_s=timeout_overrides.get("ack_timeout_s", 0.05),
        ready_timeout_s=timeout_overrides.get("ready_timeout_s", 0.05),
        action_timeout_s=timeout_overrides.get("action_timeout_s", 0.05),
    )
    holder["mock"] = mock
    return mock, received_commands


def test_normal_two_piece_flow_advances_only_from_wire_responses():
    responses = {
        CommandCode.FIXED_FOUR: (
            bytes.fromhex("66 01 01 77"),
            bytes.fromhex("66 99 02 9B 77"),
        ),
        CommandCode.PICK_1: bytes.fromhex(
            "66 11 00 0A FF EC 00 1E 24 77"
        ),
        CommandCode.PLACE_1: bytes.fromhex(
            "66 12 00 28 00 32 6C 77"
        ),
        CommandCode.PICK_2: bytes.fromhex(
            "66 21 FF F6 00 14 FF E2 0B 77"
        ),
        CommandCode.PLACE_2: bytes.fromhex(
            "66 22 00 3C 00 46 A4 77"
        ),
    }
    mock, received_commands = build_scripted_mock(responses)

    result = mock.run(PuzzleMode.FIXED_FOUR)

    assert result.success is True
    assert result.piece_count == 2
    assert received_commands == [
        CommandCode.FIXED_FOUR,
        CommandCode.PICK_1,
        CommandCode.PLACE_1,
        CommandCode.PICK_2,
        CommandCode.PLACE_2,
        CommandCode.IDLE,
    ]
    assert result.responses[0].message_type == 0x01
    assert result.responses[1].message_type == 0x99
    assert result.responses[2].delta_theta_deg == 3.0
    assert result.responses[3].delta_theta_deg is None
    assert result.responses[4].delta_theta_deg == -3.0
    assert result.trace[0].direction is TraceDirection.STM32_TX
    assert result.trace[0].packet == bytes.fromhex("66 01 01 77")
    ready_index = next(
        item.sequence
        for item in result.trace
        if item.direction is TraceDirection.VISION_TX
        and item.packet[1] == 0x99
    )
    pick_request_index = next(
        item.sequence
        for item in result.trace
        if item.direction is TraceDirection.STM32_TX
        and item.packet[1] == 0x11
    )
    assert ready_index < pick_request_index


def test_fragmented_ack_and_ready_are_reassembled():
    mock, received_commands = build_scripted_mock(
        {
            CommandCode.UNKNOWN_WHITE: (
                bytes.fromhex("66 02"),
                bytes.fromhex("02 77 66 99"),
                bytes.fromhex("01 9A 77"),
            ),
            CommandCode.PICK_1: bytes.fromhex(
                "66 11 00 00 00 00 00 00 11 77"
            ),
            CommandCode.PLACE_1: bytes.fromhex(
                "66 12 00 00 00 00 12 77"
            ),
        }
    )

    result = mock.run(PuzzleMode.UNKNOWN_WHITE)

    assert result.success is True
    assert result.piece_count == 1
    assert received_commands[-1] is CommandCode.IDLE


def test_ack_timeout_stops_before_any_action_request():
    mock, received_commands = build_scripted_mock({})

    result = mock.run(PuzzleMode.FIXED_FOUR)

    assert result.success is False
    assert result.failure_reason == "ack_timeout"
    assert received_commands == [CommandCode.FIXED_FOUR]


def test_ready_timeout_is_distinct_after_valid_ack():
    mock, received_commands = build_scripted_mock(
        {
            CommandCode.UNKNOWN_POKER: bytes.fromhex("66 03 03 77"),
        }
    )

    result = mock.run(PuzzleMode.UNKNOWN_POKER)

    assert result.success is False
    assert result.failure_reason == "ready_timeout"
    assert received_commands == [CommandCode.UNKNOWN_POKER]
    assert result.responses[0].message_type == 0x03


def test_unexpected_action_response_fails_without_sending_later_slots():
    mock, received_commands = build_scripted_mock(
        {
            CommandCode.UNKNOWN_WHITE: (
                bytes.fromhex("66 02 02 77"),
                bytes.fromhex("66 99 01 9A 77"),
            ),
            CommandCode.PICK_1: bytes.fromhex(
                "66 12 00 00 00 00 12 77"
            ),
        }
    )

    result = mock.run(PuzzleMode.UNKNOWN_WHITE)

    assert result.success is False
    assert result.failure_reason == "unexpected_response_for_pick_1"
    assert received_commands == [
        CommandCode.UNKNOWN_WHITE,
        CommandCode.PICK_1,
    ]


def test_bad_visual_checksum_degrades_to_ack_timeout():
    mock, received_commands = build_scripted_mock(
        {
            CommandCode.FIXED_FOUR: bytes.fromhex("66 01 FF 77"),
        }
    )

    result = mock.run(PuzzleMode.FIXED_FOUR)

    assert result.success is False
    assert result.failure_reason == "ack_timeout"
    assert result.responses == ()
    assert received_commands == [CommandCode.FIXED_FOUR]
