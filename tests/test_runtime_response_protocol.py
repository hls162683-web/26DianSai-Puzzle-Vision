import pytest

from piece_vision.runtime.protocol import (
    PuzzleMode,
    VisionMessageKind,
    VisionResponseStreamParser,
    pack_mode_ack,
)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (PuzzleMode.FIXED_FOUR, "66 01 01 77"),
        (PuzzleMode.UNKNOWN_WHITE, "66 02 02 77"),
        (PuzzleMode.UNKNOWN_POKER, "66 03 03 77"),
    ],
)
def test_mode_ack_is_exact_echo_frame(mode, expected):
    assert pack_mode_ack(mode) == bytes.fromhex(expected)


def test_parser_decodes_signed_pick_and_place_units():
    parser = VisionResponseStreamParser()

    responses = parser.feed(
        bytes.fromhex(
            "66 11 FD A8 FC 7C F9 C0 E7 77 "
            "66 12 02 BC FD 44 11 77"
        )
    )

    assert len(responses) == 2
    assert responses[0].kind is VisionMessageKind.PICK
    assert responses[0].message_type == 0x11
    assert responses[0].delta_xy_mm == (-60.0, -90.0)
    assert responses[0].delta_theta_deg == -160.0
    assert responses[0].raw_packet == bytes.fromhex(
        "66 11 FD A8 FC 7C F9 C0 E7 77"
    )
    assert responses[1].kind is VisionMessageKind.PLACE
    assert responses[1].message_type == 0x12
    assert responses[1].delta_xy_mm == (70.0, -70.0)
    assert responses[1].delta_theta_deg is None


def test_parser_decodes_ack_and_ready_from_fragmented_noisy_stream():
    parser = VisionResponseStreamParser()

    assert parser.feed(bytes.fromhex("00 55 66 02")) == []
    responses = parser.feed(bytes.fromhex("02 77 66 99 04 9D 77"))

    assert [item.kind for item in responses] == [
        VisionMessageKind.MODE_ACK,
        VisionMessageKind.READY,
    ]
    assert responses[0].message_type == 0x02
    assert responses[0].piece_count is None
    assert responses[1].message_type == 0x99
    assert responses[1].piece_count == 4


def test_payload_head_and_tail_values_do_not_split_a_pick_packet():
    parser = VisionResponseStreamParser()
    packet = bytes.fromhex("66 11 00 66 00 77 00 00 EE 77")

    assert parser.feed(packet[:5]) == []
    responses = parser.feed(packet[5:])

    assert len(responses) == 1
    assert responses[0].kind is VisionMessageKind.PICK
    assert responses[0].delta_xy_mm == (10.2, 11.9)
    assert responses[0].delta_theta_deg == 0.0


def test_parser_drops_bad_checksum_unknown_type_and_bad_tail_then_recovers():
    parser = VisionResponseStreamParser()

    responses = parser.feed(
        bytes.fromhex(
            "66 99 04 00 77 "
            "66 7F 7F 77 "
            "66 01 01 00 "
            "66 03 03 77"
        )
    )

    assert len(responses) == 1
    assert responses[0].kind is VisionMessageKind.MODE_ACK
    assert responses[0].message_type == 0x03


def test_parser_accepts_memoryview_and_rejects_non_bytes():
    parser = VisionResponseStreamParser()

    responses = parser.feed(memoryview(bytes.fromhex("66 01 01 77")))

    assert responses[0].kind is VisionMessageKind.MODE_ACK
    with pytest.raises(TypeError, match="chunk_must_be_bytes"):
        parser.feed("66 01 01 77")


def test_pack_mode_ack_rejects_command_code_and_raw_integer():
    from piece_vision.runtime.protocol import CommandCode

    with pytest.raises(ValueError, match="mode_must_be_PuzzleMode"):
        pack_mode_ack(CommandCode.PICK_1)
    with pytest.raises(ValueError, match="mode_must_be_PuzzleMode"):
        pack_mode_ack(0x01)
