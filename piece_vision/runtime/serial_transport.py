"""Reconnecting UART transport for the puzzle command protocol."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Callable

from piece_vision.runtime.protocol import CommandCode, CommandStreamParser


@dataclass(frozen=True)
class SerialSettings:
    port: str = "/dev/ttyAMA10"
    baudrate: int = 115200
    read_timeout_s: float = 0.01
    write_timeout_s: float = 0.0
    reconnect_delay_s: float = 0.5

    def __post_init__(self) -> None:
        if not isinstance(self.port, str) or not self.port:
            raise ValueError("port_must_be_nonempty")
        if type(self.baudrate) is not int or self.baudrate <= 0:
            raise ValueError("baudrate_must_be_positive_integer")
        for field_name in ("read_timeout_s", "write_timeout_s"):
            value = float(getattr(self, field_name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{field_name}_must_be_nonnegative")
            object.__setattr__(self, field_name, value)
        reconnect = float(self.reconnect_delay_s)
        if not math.isfinite(reconnect) or reconnect <= 0:
            raise ValueError("reconnect_delay_s_must_be_positive")
        object.__setattr__(self, "reconnect_delay_s", reconnect)


@dataclass(frozen=True)
class SerialStatus:
    running: bool
    connected: bool
    last_rx_hex: str | None
    last_tx_hex: str | None
    last_exception: str | None


SerialFactory = Callable[[SerialSettings], object]
CommandCallback = Callable[[CommandCode], None]


class SerialTransport:
    def __init__(
        self,
        settings: SerialSettings,
        *,
        serial_factory: SerialFactory | None = None,
    ) -> None:
        if not isinstance(settings, SerialSettings):
            raise ValueError("settings_must_be_SerialSettings")
        self._settings = settings
        self._serial_factory = (
            serial_factory or self._default_serial_factory
        )
        self._parser = CommandStreamParser()
        self._state_lock = threading.Lock()
        self._port_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._port = None
        self._thread: threading.Thread | None = None
        self._callback: CommandCallback | None = None
        self._running = False
        self._connected = False
        self._last_rx_hex: str | None = None
        self._last_tx_hex: str | None = None
        self._last_exception: str | None = None

    @staticmethod
    def _default_serial_factory(settings: SerialSettings):
        import serial

        return serial.Serial(
            port=settings.port,
            baudrate=settings.baudrate,
            bytesize=serial.EIGHTBITS,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=settings.read_timeout_s,
            write_timeout=settings.write_timeout_s,
        )

    def start(self, on_command: CommandCallback) -> None:
        if not callable(on_command):
            raise ValueError("on_command_must_be_callable")
        with self._state_lock:
            if self._running:
                return
            self._callback = on_command
            self._running = True
            self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._receive_loop,
            name="puzzle-uart-rx",
            daemon=True,
        )
        self._thread.start()

    def _receive_loop(self) -> None:
        while not self._stop_event.is_set():
            port = self._current_port()
            if port is None:
                try:
                    candidate = self._serial_factory(self._settings)
                except Exception as error:
                    self._record_exception(error)
                    self._stop_event.wait(
                        self._settings.reconnect_delay_s
                    )
                    continue
                with self._port_lock:
                    if self._stop_event.is_set():
                        self._close_quietly(candidate)
                        break
                    self._port = candidate
                with self._state_lock:
                    self._connected = True
                port = candidate

            try:
                chunk = port.read(256)
                if not chunk:
                    continue
                chunk = bytes(chunk)
                with self._state_lock:
                    self._last_rx_hex = self._hex(chunk)
                for command in self._parser.feed(chunk):
                    callback = self._callback
                    if callback is not None:
                        callback(command)
            except Exception as error:
                self._record_exception(error)
                self._disconnect(port)
                self._stop_event.wait(self._settings.reconnect_delay_s)

    def _current_port(self):
        with self._port_lock:
            return self._port

    def send(self, packet: bytes) -> bool:
        if not isinstance(packet, (bytes, bytearray, memoryview)):
            raise ValueError("packet_must_be_bytes")
        complete_packet = bytes(packet)
        if not complete_packet:
            raise ValueError("packet_must_not_be_empty")

        with self._port_lock:
            port = self._port
            if port is None:
                return False
            try:
                written = port.write(complete_packet)
                if written is not None and written != len(complete_packet):
                    raise OSError("short_write")
            except Exception as error:
                self._record_exception(error)
                if self._port is port:
                    self._port = None
                self._close_quietly(port)
                with self._state_lock:
                    self._connected = False
                return False
            with self._state_lock:
                self._last_tx_hex = self._hex(complete_packet)
            return True

    def status(self) -> SerialStatus:
        with self._state_lock:
            return SerialStatus(
                running=self._running,
                connected=self._connected,
                last_rx_hex=self._last_rx_hex,
                last_tx_hex=self._last_tx_hex,
                last_exception=self._last_exception,
            )

    def stop(self) -> None:
        with self._state_lock:
            if not self._running and self._thread is None:
                return
            self._running = False
        self._stop_event.set()
        with self._port_lock:
            port = self._port
            self._port = None
            if port is not None:
                self._close_quietly(port)
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._thread = None
        with self._state_lock:
            self._connected = False

    def _disconnect(self, port: object) -> None:
        with self._port_lock:
            if self._port is port:
                self._port = None
            self._close_quietly(port)
        with self._state_lock:
            self._connected = False

    def _record_exception(self, error: Exception) -> None:
        with self._state_lock:
            self._last_exception = type(error).__name__

    @staticmethod
    def _close_quietly(port: object) -> None:
        try:
            port.close()
        except Exception:
            pass

    @staticmethod
    def _hex(data: bytes) -> str:
        return " ".join(f"{byte:02X}" for byte in data)
