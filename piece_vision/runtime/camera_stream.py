"""Thread-safe latest-frame V4L2 camera service."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraSettings:
    device_index: int = 0
    width: int = 640
    height: int = 480
    requested_fps: int = 60
    buffer_size: int = 1
    fourcc: str = "MJPG"

    def __post_init__(self) -> None:
        for field_name in (
            "device_index",
            "width",
            "height",
            "requested_fps",
            "buffer_size",
        ):
            value = getattr(self, field_name)
            lower = 0 if field_name == "device_index" else 1
            if type(value) is not int or value < lower:
                raise ValueError(f"{field_name}_must_be_valid_integer")
        if not isinstance(self.fourcc, str) or len(self.fourcc) != 4:
            raise ValueError("fourcc_must_have_four_characters")


@dataclass(frozen=True)
class FrameSnapshot:
    frame: np.ndarray
    frame_id: int
    captured_monotonic_s: float


@dataclass(frozen=True)
class CameraStatus:
    running: bool
    connected: bool
    frame_id: int
    observed_fps: float
    last_error: str | None


CaptureFactory = Callable[[int, int], object]


class LatestFrameCamera:
    def __init__(
        self,
        settings: CameraSettings,
        *,
        capture_factory: CaptureFactory | None = None,
    ) -> None:
        if not isinstance(settings, CameraSettings):
            raise ValueError("settings_must_be_CameraSettings")
        self._settings = settings
        self._capture_factory = capture_factory or self._default_capture
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._capture = None
        self._thread: threading.Thread | None = None
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._captured_monotonic_s = 0.0
        self._observed_fps = 0.0
        self._last_error: str | None = None
        self._running = False
        self._connected = False

    @staticmethod
    def _default_capture(device_index: int, backend: int):
        return cv2.VideoCapture(device_index, backend)

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._last_error = None
            self._stop_event.clear()

        capture = self._capture_factory(
            self._settings.device_index,
            cv2.CAP_V4L2,
        )
        self._capture = capture
        try:
            if capture is None or not capture.isOpened():
                raise RuntimeError("camera_open_failed")
            self._configure(capture)
            success, frame = capture.read()
            if not success or frame is None:
                raise RuntimeError("camera_first_frame_failed")
            self._validate_frame(frame)
        except Exception as error:
            self._release_capture()
            message = (
                str(error)
                if isinstance(error, RuntimeError)
                else f"camera_start_exception:{type(error).__name__}"
            )
            with self._lock:
                self._last_error = message
                self._running = False
                self._connected = False
            raise RuntimeError(message) from error

        with self._lock:
            self._publish_locked(frame, time.monotonic())
            self._running = True
            self._connected = True
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="latest-frame-camera",
            daemon=True,
        )
        self._thread.start()

    def _configure(self, capture: object) -> None:
        capture.set(
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*self._settings.fourcc),
        )
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._settings.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._settings.height)
        capture.set(cv2.CAP_PROP_FPS, self._settings.requested_fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, self._settings.buffer_size)

    def _validate_frame(self, frame: np.ndarray) -> None:
        expected = (
            self._settings.height,
            self._settings.width,
            3,
        )
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.shape != expected
        ):
            raise RuntimeError("camera_frame_shape_mismatch")

    def _capture_loop(self) -> None:
        window_started = time.monotonic()
        frames_in_window = 0
        while not self._stop_event.wait(0.001):
            capture = self._capture
            if capture is None:
                break
            try:
                if not capture.grab():
                    continue
                success, frame = capture.retrieve()
                if not success or frame is None:
                    continue
                self._validate_frame(frame)
                captured_at = time.monotonic()
                with self._lock:
                    self._publish_locked(frame, captured_at)
                frames_in_window += 1
                elapsed = captured_at - window_started
                if elapsed >= 1.0:
                    with self._lock:
                        self._observed_fps = frames_in_window / elapsed
                    frames_in_window = 0
                    window_started = captured_at
            except Exception as error:
                with self._lock:
                    self._last_error = (
                        f"camera_capture_exception:{type(error).__name__}"
                    )
                    self._connected = False
                break

    def _publish_locked(
        self,
        frame: np.ndarray,
        captured_monotonic_s: float,
    ) -> None:
        self._frame = frame.copy()
        self._frame_id += 1
        self._captured_monotonic_s = float(captured_monotonic_s)

    def latest(self, copy_frame: bool = True) -> FrameSnapshot | None:
        with self._lock:
            if self._frame is None:
                return None
            frame = self._frame.copy() if copy_frame else self._frame
            return FrameSnapshot(
                frame=frame,
                frame_id=self._frame_id,
                captured_monotonic_s=self._captured_monotonic_s,
            )

    def status(self) -> CameraStatus:
        with self._lock:
            return CameraStatus(
                running=self._running,
                connected=self._connected,
                frame_id=self._frame_id,
                observed_fps=self._observed_fps,
                last_error=self._last_error,
            )

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._thread = None
        self._release_capture()
        with self._lock:
            self._running = False
            self._connected = False

    def _release_capture(self) -> None:
        capture = self._capture
        self._capture = None
        if capture is not None:
            try:
                capture.release()
            except Exception:
                pass
