import cv2
import numpy as np

from piece_vision.metric_types import MetricPieceObservation


ONE_RECTANGLE = (
    np.array([[0, 0], [100, 0], [100, 60], [0, 60]], dtype=float),
)

TWO_DIAGONAL_PIECES = (
    np.array([[0, 0], [100, 0], [100, 60]], dtype=float),
    np.array([[0, 0], [100, 60], [0, 60]], dtype=float),
)

THREE_VERTICAL_STRIPS = (
    np.array([[0, 0], [35, 0], [35, 60], [0, 60]], dtype=float),
    np.array([[35, 0], [70, 0], [70, 60], [35, 60]], dtype=float),
    np.array([[70, 0], [100, 0], [100, 60], [70, 60]], dtype=float),
)

FOUR_FAN_PIECES = (
    np.array([[0, 0], [100, 0], [50, 30]], dtype=float),
    np.array([[100, 0], [100, 60], [50, 30]], dtype=float),
    np.array([[100, 60], [0, 60], [50, 30]], dtype=float),
    np.array([[0, 60], [0, 0], [50, 30]], dtype=float),
)

PARTIAL_DIAGONAL_PIECES = (
    np.array([[0, 0], [20, 0], [36, 12], [0, 20]], dtype=float),
    np.array([[20, 0], [100, 0], [100, 60]], dtype=float),
    np.array([[0, 20], [36, 12], [76, 42], [0, 30]], dtype=float),
    np.array([[0, 30], [76, 42], [100, 60], [0, 60]], dtype=float),
)


def observations_from_target_polygons(polygons, poses):
    observations = []
    for instance_id, (target_polygon, pose) in enumerate(
        zip(polygons, poses),
        start=1,
    ):
        theta_deg, translation = pose
        theta = np.deg2rad(theta_deg)
        rotation = np.array(
            [
                [np.cos(theta), -np.sin(theta)],
                [np.sin(theta), np.cos(theta)],
            ],
            dtype=np.float64,
        )
        observed = (
            np.asarray(target_polygon, dtype=np.float64) @ rotation.T
            + np.asarray(translation, dtype=np.float64)
        )
        moments = cv2.moments(observed.astype(np.float32))
        centroid = np.array(
            [
                moments["m10"] / moments["m00"],
                moments["m01"] / moments["m00"],
            ],
            dtype=np.float64,
        )
        observations.append(
            MetricPieceObservation(
                instance_id=instance_id,
                vertices_mm=observed,
                centroid_mm=tuple(centroid),
                grip_point_mm=tuple(centroid),
            )
        )
    return observations
