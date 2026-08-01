import sys
import threading
import time
import types

import pytest

from piece_vision.runtime.protocol import CommandCode
from piece_vision.runtime.serial_transport import (
    SerialSettings,
    SerialTransport,
)


def wait_until(predicate, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition_not_met_before_timeout")


class FakeSerial:
    def __init__(self, incoming=None, *, fail_read=False, write_barrier=None):
        self.incoming = list(incoming or [])
        self.fail_read = fail_read
        self.write_barrier = write_barrier
        self.writes = []
        self.closed = False
        self.close_calls = 0
        self._lock = threading.Lock()

    def read(self, size):
        if self.fail_read:
            self.fail_read = False
            raise OSError("read failed")
        with self._lock:
            if self.incoming:
                return self.incoming.pop(0)
        time.sleep(0.002)
        return b""

    def write(self, packet):
        if self.write_barrier is not None:
            self.write_barrier.wait(timeout=1.0)
        with self._lock:
            self.writes.append(bytes(packet))
        return len(packet)

    def close(self):
        self.closed = True
        self.close_calls += 1


def test_transport_decodes_commands_and_writes_complete_response():
    fake = FakeSerial(
        incoming=[bytes.fromhex("66 01 01 77 66 11 11 77")]
    )
    received = []
    transport = SerialTransport(
        SerialSettings(),
        serial_factory=lambda settings: fake,
    )

    transport.start(received.append)
    wait_until(
        lambda: received
        == [CommandCode.FIXED_FOUR, CommandCode.PICK_1]
    )
    assert transport.send(bytes.fromhex("66 01 01 77")) is True

    assert fake.writes == [bytes.fromhex("66 01 01 77")]
    assert transport.status().last_rx_hex == "66 01 01 77 66 11 11 77"
    assert transport.status().last_tx_hex == "66 01 01 77"
    transport.stop()


def test_default_settings_match_real_uart_contract():
    settings = SerialSettings()

    assert settings.port == "/dev/ttyAMA10"
    assert settings.baudrate == 115200
    assert settings.read_timeout_s == 0.01
    assert settings.write_timeout_s == 0.0
    assert settings.reconnect_delay_s == 0.5


def test_default_factory_opens_pyserial_as_115200_8n1(monkeypatch):
    captured = {}

    def serial_constructor(**kwargs):
        captured.update(kwargs)
        return FakeSerial()

    fake_module = types.SimpleNamespace(
        Serial=serial_constructor,
        EIGHTBITS=8,
        PARITY_NONE="N",
        STOPBITS_ONE=1,
    )
    monkeypatch.setitem(sys.modules, "serial", fake_module)

    port = SerialTransport._default_serial_factory(SerialSettings())

    assert isinstance(port, FakeSerial)
    assert captured == {
        "port": "/dev/ttyAMA10",
        "baudrate": 115200,
        "bytesize": 8,
        "parity": "N",
        "stopbits": 1,
        "timeout": 0.01,
        "write_timeout": 0.0,
    }


def test_read_exception_closes_failed_port_and_reconnects():
    failed = FakeSerial(fail_read=True)
    replacement = FakeSerial(incoming=[bytes.fromhex("66 12 12 77")])
    ports = [failed, replacement]
    received = []
    settings = SerialSettings(reconnect_delay_s=0.001)
    transport = SerialTransport(
        settings,
        serial_factory=lambda _: ports.pop(0),
    )

    transport.start(received.append)
    wait_until(lambda: received == [CommandCode.PLACE_1])

    assert failed.close_calls == 1
    assert transport.status().connected is True
    assert transport.status().last_exception == "OSError"
    transport.stop()


def test_send_uses_one_write_lock_for_concurrent_callers():
    fake = FakeSerial()
    transport = SerialTransport(
        SerialSettings(),
        serial_factory=lambda _: fake,
    )
    transport.start(lambda command: None)
    wait_until(lambda: transport.status().connected)
    packets = [bytes((0x66, value, value, 0x77)) for value in (1, 2, 3)]
    threads = [
        threading.Thread(target=transport.send, args=(packet,))
        for packet in packets
    ]

    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(fake.writes) == sorted(packets)
    transport.stop()


def test_send_while_disconnected_returns_false_and_never_queues():
    fake = FakeSerial()
    transport = SerialTransport(
        SerialSettings(reconnect_delay_s=0.05),
        serial_factory=lambda _: (_ for _ in ()).throw(OSError("offline")),
    )

    assert transport.send(bytes.fromhex("66 01 01 77")) is False
    transport.start(lambda command: None)
    time.sleep(0.01)
    assert transport.send(bytes.fromhex("66 01 01 77")) is False
    transport.stop()
    assert fake.writes == []


def test_stop_closes_port_joins_thread_and_is_idempotent():
    fake = FakeSerial()
    transport = SerialTransport(
        SerialSettings(),
        serial_factory=lambda _: fake,
    )
    transport.start(lambda command: None)
    wait_until(lambda: transport.status().connected)

    transport.stop()
    transport.stop()

    assert fake.close_calls == 1
    assert transport.status().running is False
    assert transport.status().connected is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"port": ""},
        {"baudrate": 0},
        {"read_timeout_s": -1},
        {"write_timeout_s": -1},
        {"reconnect_delay_s": 0},
    ],
)
def test_serial_settings_reject_invalid_values(kwargs):
    with pytest.raises(ValueError):
        SerialSettings(**kwargs)
