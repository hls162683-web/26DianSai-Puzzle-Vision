import math

import pytest

from piece_vision.runtime import protocol


def command(name):
    return getattr(protocol.CommandCode, name)


def packer(name):
    result = getattr(protocol, name, None)
    assert result is not None, f"{name} must be public"
    return result


def test_parser_recovers_slot_commands_from_noise_and_fragmentation():
    parser = protocol.CommandStreamParser()

    assert parser.feed(b"\x00\x66\x01") == []
    assert parser.feed(b"\x01\x77\x66\x11\x11\x77") == [
        protocol.CommandCode.FIXED_FOUR,
        command("PICK_1"),
    ]


@pytest.mark.parametrize(
    ("raw", "name"),
    [
        ("66 11 11 77", "PICK_1"),
        ("66 12 12 77", "PLACE_1"),
        ("66 21 21 77", "PICK_2"),
        ("66 22 22 77", "PLACE_2"),
        ("66 31 31 77", "PICK_3"),
        ("66 32 32 77", "PLACE_3"),
        ("66 41 41 77", "PICK_4"),
        ("66 42 42 77", "PLACE_4"),
    ],
)
def test_parser_accepts_every_exact_slot_request(raw, name):
    assert protocol.CommandStreamParser().feed(bytes.fromhex(raw)) == [
        command(name)
    ]


def test_parser_silently_drops_bad_checksum_bad_tail_and_unknown_command():
    parser = protocol.CommandStreamParser()

    assert parser.feed(
        bytes.fromhex(
            "66 01 02 77 "
            "66 11 11 00 "
            "66 7F 7F 77 "
            "66 12 12 77"
        )
    ) == [command("PLACE_1")]


def test_pack_exact_v2_frames():
    assert packer("pack_ready")(4) == bytes.fromhex("66 99 04 9D 77")
    assert packer("pack_pick")(
        command("PICK_1"),
        (-60.0, -90.0),
        -160.0,
    ) == bytes.fromhex("66 11 FD A8 FC 7C F9 C0 E7 77")
    assert packer("pack_place")(
        command("PLACE_1"),
        (70.0, -70.0),
    ) == bytes.fromhex("66 12 02 BC FD 44 11 77")


def test_pack_pick_encodes_negative_angle_as_signed_big_endian():
    packet = packer("pack_pick")(
        command("PICK_2"),
        (50.0, -100.0),
        -35.2,
    )

    assert packet[6:8] == bytes.fromhex("FE A0")
    assert len(packet) == 10


def test_place_has_no_theta_and_is_exactly_eight_bytes():
    packet = packer("pack_place")(command("PLACE_4"), (-1.0, 2.0))

    assert packet == bytes.fromhex("66 42 FF F6 00 14 4B 77")
    assert len(packet) == 8


@pytest.mark.parametrize(
    ("point", "expected_raw"),
    [
        ((-3276.8, -3276.8), (-32768, -32768)),
        ((3276.7, 3276.7), (32767, 32767)),
    ],
)
def test_pick_accepts_full_signed_int16_motion_range(point, expected_raw):
    packet = packer("pack_pick")(command("PICK_3"), point, 0.0)

    assert int.from_bytes(packet[2:4], "big", signed=True) == expected_raw[0]
    assert int.from_bytes(packet[4:6], "big", signed=True) == expected_raw[1]


def test_pick_accepts_negative_180_but_rejects_positive_180_degrees():
    packet = packer("pack_pick")(
        command("PICK_1"),
        (0.0, 0.0),
        -180.0,
    )
    assert int.from_bytes(packet[6:8], "big", signed=True) == -1800

    with pytest.raises(ValueError, match="delta_theta_deg_out_of_range"):
        packer("pack_pick")(command("PICK_1"), (0.0, 0.0), 180.0)


@pytest.mark.parametrize("count", [0, 5, -1, True, 1.5])
def test_ready_rejects_invalid_piece_count(count):
    with pytest.raises(ValueError, match="piece_count"):
        packer("pack_ready")(count)


def test_packers_reject_the_wrong_slot_kind():
    with pytest.raises(ValueError, match="pick_slot"):
        packer("pack_pick")(command("PLACE_1"), (0.0, 0.0), 0.0)
    with pytest.raises(ValueError, match="place_slot"):
        packer("pack_place")(command("PICK_1"), (0.0, 0.0))


@pytest.mark.parametrize(
    ("point", "message"),
    [
        ((-3276.9, 0.0), "x_mm_out_of_range"),
        ((3276.8, 0.0), "x_mm_out_of_range"),
        ((0.0, -3276.9), "y_mm_out_of_range"),
        ((0.0, 3276.8), "y_mm_out_of_range"),
        ((math.nan, 0.0), "x_mm_must_be_finite"),
        ((0.0, math.inf), "y_mm_must_be_finite"),
    ],
)
def test_pick_rejects_unencodable_motion_values(point, message):
    with pytest.raises(ValueError, match=message):
        packer("pack_pick")(command("PICK_1"), point, 0.0)


@pytest.mark.parametrize("point", [(), (1.0,), (1.0, 2.0, 3.0), "12"])
def test_pick_rejects_wrong_coordinate_shape(point):
    with pytest.raises(ValueError, match="xy_mm_must_have_two_values"):
        packer("pack_pick")(command("PICK_1"), point, 0.0)


@pytest.mark.parametrize("angle", [math.nan, math.inf, -180.1, 180.0])
def test_pick_rejects_nonfinite_or_out_of_range_angle(angle):
    with pytest.raises(ValueError, match="delta_theta_deg"):
        packer("pack_pick")(command("PICK_1"), (0.0, 0.0), angle)
