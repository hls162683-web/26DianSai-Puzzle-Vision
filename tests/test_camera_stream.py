import threading
import time

import cv2
import numpy as np
import pytest

from piece_vision.runtime.camera_stream import CameraSettings, LatestFrameCamera


def wait_until(predicate, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition_not_met_before_timeout")


class FakeCapture:
    def __init__(self, frames, *, opened=True, first_read_ok=True):
        self.frames = [frame.copy() for frame in frames]
        self.opened = opened
        self.first_read_ok = first_read_ok
        self.set_values = {}
        self.release_calls = 0
        self.grab_calls = 0
        self.retrieve_calls = 0
        self._index = 0
        self._grabbed = None
        self._lock = threading.Lock()

    def isOpened(self):
        return self.opened

    def set(self, prop, value):
        self.set_values[prop] = value
        return True

    def read(self):
        with self._lock:
            if not self.first_read_ok or not self.frames:
                return False, None
            self._index = 1
            return True, self.frames[0].copy()

    def grab(self):
        with self._lock:
            self.grab_calls += 1
            if self._index >= len(self.frames):
                return False
            self._grabbed = self.frames[self._index].copy()
            self._index += 1
            return True

    def retrieve(self):
        with self._lock:
            self.retrieve_calls += 1
            if self._grabbed is None:
                return False, None
            frame = self._grabbed
            self._grabbed = None
            return True, frame

    def release(self):
        self.release_calls += 1
        self.opened = False


def test_start_configures_camera_and_publishes_first_frame():
    fake = FakeCapture([np.full((480, 640, 3), 7, np.uint8)])
    camera = LatestFrameCamera(
        CameraSettings(),
        capture_factory=lambda device, backend: fake,
    )

    camera.start()
    snapshot = camera.latest()

    assert snapshot.frame.shape == (480, 640, 3)
    assert snapshot.frame_id >= 1
    assert fake.set_values[cv2.CAP_PROP_FRAME_WIDTH] == 640
    assert fake.set_values[cv2.CAP_PROP_FRAME_HEIGHT] == 480
    assert fake.set_values[cv2.CAP_PROP_FPS] == 60
    assert fake.set_values[cv2.CAP_PROP_BUFFERSIZE] == 1
    assert fake.set_values[cv2.CAP_PROP_FOURCC] == cv2.VideoWriter_fourcc(
        *"MJPG"
    )
    camera.stop()


def test_open_failure_releases_capture_and_raises():
    fake = FakeCapture([], opened=False)
    camera = LatestFrameCamera(
        CameraSettings(),
        capture_factory=lambda device, backend: fake,
    )

    with pytest.raises(RuntimeError, match="camera_open_failed"):
        camera.start()

    assert fake.release_calls == 1
    assert camera.status().connected is False


@pytest.mark.parametrize(
    ("fake", "message"),
    [
        (FakeCapture([], first_read_ok=False), "camera_first_frame_failed"),
        (
            FakeCapture([np.zeros((240, 320, 3), dtype=np.uint8)]),
            "camera_frame_shape_mismatch",
        ),
    ],
)
def test_bad_first_frame_releases_capture_and_raises(fake, message):
    camera = LatestFrameCamera(
        CameraSettings(),
        capture_factory=lambda device, backend: fake,
    )

    with pytest.raises(RuntimeError, match=message):
        camera.start()

    assert fake.release_calls == 1


def test_latest_returns_copied_frame_by_default():
    fake = FakeCapture([np.full((480, 640, 3), 9, np.uint8)])
    camera = LatestFrameCamera(
        CameraSettings(),
        capture_factory=lambda device, backend: fake,
    )
    camera.start()

    first = camera.latest()
    first.frame[:] = 0
    second = camera.latest()

    assert np.all(second.frame == 9)
    assert first.frame is not second.frame
    camera.stop()


def test_capture_thread_uses_grab_retrieve_and_monotonic_ids():
    fake = FakeCapture(
        [
            np.full((480, 640, 3), 1, np.uint8),
            np.full((480, 640, 3), 2, np.uint8),
            np.full((480, 640, 3), 3, np.uint8),
        ]
    )
    camera = LatestFrameCamera(
        CameraSettings(),
        capture_factory=lambda device, backend: fake,
    )
    camera.start()
    first_id = camera.latest().frame_id

    wait_until(lambda: camera.latest().frame_id >= first_id + 2)
    newest = camera.latest()

    assert np.all(newest.frame == 3)
    assert fake.grab_calls >= 2
    assert fake.retrieve_calls >= 2
    assert camera.status().observed_fps >= 0.0
    camera.stop()


def test_stop_is_idempotent_and_releases_once():
    fake = FakeCapture([np.zeros((480, 640, 3), dtype=np.uint8)])
    camera = LatestFrameCamera(
        CameraSettings(),
        capture_factory=lambda device, backend: fake,
    )
    camera.start()

    camera.stop()
    camera.stop()

    assert fake.release_calls == 1
    assert camera.status().running is False
    assert camera.status().connected is False


def test_latest_before_start_returns_none_and_settings_validate_contract():
    camera = LatestFrameCamera(
        CameraSettings(),
        capture_factory=lambda device, backend: None,
    )
    assert camera.latest() is None

    with pytest.raises(ValueError, match="fourcc"):
        CameraSettings(fourcc="BAD")
    with pytest.raises(ValueError, match="width"):
        CameraSettings(width=0)
