"""Small OpenCV adapter for collecting an ordered list of manual points."""

from typing import Sequence

import cv2
import numpy as np


def collect_points(
    image_bgr: np.ndarray,
    *,
    labels: Sequence[str],
    window_name: str,
) -> np.ndarray | None:
    """Collect left clicks in label order; Enter accepts, R resets, Esc cancels."""

    if (
        not isinstance(image_bgr, np.ndarray)
        or image_bgr.ndim != 3
        or image_bgr.shape[2] != 3
        or image_bgr.size == 0
    ):
        raise ValueError("invalid_image")
    label_values = tuple(str(label) for label in labels)
    if not label_values or any(not label for label in label_values):
        raise ValueError("invalid_labels")
    if not isinstance(window_name, str) or not window_name:
        raise ValueError("invalid_window_name")

    points: list[tuple[float, float]] = []

    def on_mouse(event, x, y, flags, userdata):
        del flags, userdata
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < len(label_values):
            points.append((float(x), float(y)))

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, on_mouse)
    try:
        while True:
            display = image_bgr.copy()
            for index, point in enumerate(points):
                x, y = int(round(point[0])), int(round(point[1]))
                cv2.drawMarker(
                    display,
                    (x, y),
                    (0, 255, 255),
                    cv2.MARKER_CROSS,
                    20,
                    2,
                )
                cv2.putText(
                    display,
                    f"{index + 1}:{label_values[index]}",
                    (x + 8, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            cv2.imshow(window_name, display)
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("r"), ord("R")):
                points.clear()
            elif key in (10, 13) and len(points) == len(label_values):
                return np.asarray(points, dtype=np.float64)
            elif key == 27:
                return None
    finally:
        cv2.destroyWindow(window_name)
