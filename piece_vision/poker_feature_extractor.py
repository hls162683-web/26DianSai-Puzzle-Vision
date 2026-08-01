"""Extract poker-specific features (edges, ink) from frame + metric observations."""

from __future__ import annotations

import math
from typing import List, Sequence

import cv2
import numpy as np

from piece_vision.metric_types import MetricPieceObservation
from piece_vision.poker_types import (
    PokerEdgeFeature,
    PokerPiece,
    PokerSolverParams,
)


def _normalize_angle_deg(angle: float) -> float:
    while angle <= -180.0:
        angle += 360.0
    while angle > 180.0:
        angle -= 360.0
    return angle


# ---------------------------------------------------------------------------
# Pixel-space helpers – mirror E-puzzle-2026 piece_detector utilities
# ---------------------------------------------------------------------------

def _contour_center(contour: np.ndarray) -> np.ndarray:
    moments = cv2.moments(contour)
    if abs(moments["m00"]) < 1e-6:
        pts = contour.reshape(-1, 2).astype(np.float32)
        return pts.mean(axis=0)
    return np.array(
        [moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]],
        dtype=np.float32,
    )


def _order_polygon_clockwise(poly: np.ndarray) -> np.ndarray:
    pts = poly.reshape(-1, 2).astype(np.float32)
    c = pts.mean(axis=0)
    order = np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))
    return pts[order]


def _pca_angle_deg(points: np.ndarray) -> float:
    pts = points.reshape(-1, 2).astype(np.float32)
    pts -= pts.mean(axis=0)
    if len(pts) < 2:
        return 0.0
    cov = np.cov(pts.T)
    vals, vecs = np.linalg.eig(cov)
    vec = vecs[:, int(np.argmax(vals))]
    return _normalize_angle_deg(
        math.degrees(math.atan2(float(vec[1]), float(vec[0])))
    )


def _simplify_short_polygon_edges(poly: np.ndarray) -> np.ndarray:
    """Remove tiny hull edges caused by glare without changing real cuts."""
    result = _order_polygon_clockwise(poly)
    while len(result) > 3:
        vectors = np.roll(result, -1, axis=0) - result
        lengths = np.linalg.norm(vectors, axis=1)
        perimeter = float(np.sum(lengths))
        edge_index = int(np.argmin(lengths))
        threshold = max(10.0, perimeter * 0.055)
        if float(lengths[edge_index]) >= threshold:
            break

        def _candidate_score(candidate: np.ndarray) -> float:
            original_area = max(
                abs(float(cv2.contourArea(result.astype(np.float32)))), 1.0
            )
            candidate_area = abs(
                float(cv2.contourArea(candidate.astype(np.float32)))
            )
            area_loss = abs(original_area - candidate_area) / original_area
            right_error = 1.0
            for idx in range(len(candidate)):
                a = candidate[(idx - 1) % len(candidate)] - candidate[idx]
                b = candidate[(idx + 1) % len(candidate)] - candidate[idx]
                denom = max(
                    float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-6
                )
                angle = math.degrees(
                    math.acos(float(np.clip(np.dot(a, b) / denom, -1.0, 1.0)))
                )
                right_error = min(right_error, abs(angle - 90.0) / 90.0)
            remaining = np.linalg.norm(
                np.roll(candidate, -1, axis=0) - candidate, axis=1
            )
            short_penalty = (
                max(0.0, threshold - float(np.min(remaining))) / threshold
            )
            return area_loss * 2.0 + right_error * 0.35 + short_penalty * 0.20

        delete_first = np.delete(result, edge_index, axis=0)
        delete_second = np.delete(
            result, (edge_index + 1) % len(result), axis=0
        )
        result = min(
            (delete_first, delete_second), key=_candidate_score
        )
    return _order_polygon_clockwise(result)


def _merge_near_collinear_vertices(poly: np.ndarray) -> np.ndarray:
    """Remove a noise vertex only when it splits one nearly straight edge."""
    result = _order_polygon_clockwise(poly)
    changed = True
    while changed and len(result) > 3:
        changed = False
        perimeter = float(
            np.sum(
                np.linalg.norm(np.roll(result, -1, axis=0) - result, axis=1)
            )
        )
        for index, vertex in enumerate(result):
            previous = result[(index - 1) % len(result)] - vertex
            following = result[(index + 1) % len(result)] - vertex
            previous_length = float(np.linalg.norm(previous))
            following_length = float(np.linalg.norm(following))
            denom = max(previous_length * following_length, 1e-6)
            angle = math.degrees(
                math.acos(
                    float(np.clip(np.dot(previous, following) / denom, -1.0, 1.0))
                )
            )
            short_ratio = min(previous_length, following_length) / max(
                perimeter, 1.0
            )
            if angle >= 155.0 and short_ratio <= 0.12:
                result = np.delete(result, index, axis=0)
                changed = True
                break
    return _order_polygon_clockwise(result)


def _approx_contest_polygon(
    contour: np.ndarray, perimeter: float
) -> np.ndarray:
    """Approximate a fragment as convex hull polygon (max 5 vertices)."""
    hull = cv2.convexHull(contour)
    hull_perimeter = cv2.arcLength(hull, True)
    best = cv2.approxPolyDP(hull, 0.018 * hull_perimeter, True)
    for eps in (0.018, 0.024, 0.030, 0.036, 0.042, 0.050, 0.060, 0.075):
        approx = cv2.approxPolyDP(hull, eps * hull_perimeter, True)
        if 3 <= len(approx) <= 5:
            return approx
        if len(approx) >= 3:
            best = approx
    return best


# ---------------------------------------------------------------------------
# Texture descriptor – ported from E-puzzle-2026 descriptor_for_edge
# ---------------------------------------------------------------------------

def _descriptor_for_edge(
    frame_bgr: np.ndarray,
    piece_mask: np.ndarray,
    center_px: np.ndarray,
    p0_px: np.ndarray,
    p1_px: np.ndarray,
    params: PokerSolverParams,
) -> np.ndarray:
    """Sample 4-channel texture strip along one polygon edge."""
    vec = p1_px - p0_px
    length = float(np.linalg.norm(vec))
    if length < 1e-6:
        return np.zeros((params.texture_samples, 4), dtype=np.float32)

    tangent = vec / length
    normal = np.array([-tangent[1], tangent[0]], dtype=np.float32)
    mid = (p0_px + p1_px) * 0.5
    # Point normal toward the piece interior
    if float(np.dot(center_px - mid, normal)) < 0:
        normal = -normal

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    samples: list[list[float]] = []

    for t in np.linspace(0.08, 0.92, params.texture_samples):
        base = p0_px + vec * float(t)
        values: list[tuple[float, float, float, float]] = []
        for off in (
            2.0,
            float(params.texture_strip_px),
            float(params.texture_strip_px * 2),
        ):
            point = base + normal * off
            x = int(round(float(point[0])))
            y = int(round(float(point[1])))
            if x < 0 or x >= w or y < 0 or y >= h or piece_mask[y, x] == 0:
                values.append((0.0, 0.0, 0.0, 0.0))
                continue
            hh, ss, vv = hsv[y, x]
            dark = 1.0 if vv < 105 else 0.0
            red = 1.0 if (ss > 55 and (hh < 12 or hh > 155)) else 0.0
            ink = 1.0 if (dark or red) else 0.0
            values.append((float(gray[y, x]) / 255.0, dark, red, ink))
        samples.append(
            np.mean(np.array(values, dtype=np.float32), axis=0).tolist()
        )
    return np.array(samples, dtype=np.float32)


def _extract_ink_points(
    frame_bgr: np.ndarray, piece_mask: np.ndarray
) -> np.ndarray:
    """Return sparse black/red print pixels, excluding the cut boundary."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    dark = value < 118
    red = (saturation > 65) & (value > 45) & ((hue < 13) | (hue > 165))
    interior = cv2.erode(
        piece_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        iterations=1,
    )
    ink = (dark | red) & (interior > 0)
    ys, xs = np.nonzero(ink)
    if len(xs) == 0:
        return np.empty((0, 2), dtype=np.float32)
    keep = ((xs & 1) == 0) & ((ys & 1) == 0)
    return np.column_stack((xs[keep], ys[keep])).astype(np.float32)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_poker_pieces(
    frame_bgr: np.ndarray,
    observations: Sequence[MetricPieceObservation],
    params: PokerSolverParams,
) -> List[PokerPiece]:
    """Build PokerPiece list from frame and metric observations.

    Pixel-space data is retained for corner-crop / texture extraction,
    while edge lengths and centroids are computed in mm space.
    """
    if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError("frame_bgr must be a BGR image")
    h, w = frame_bgr.shape[:2]

    # --- Build whole-frame piece mask (pixel space) ---
    full_mask = np.zeros((h, w), dtype=np.uint8)
    pieces: List[PokerPiece] = []

    for obs in observations:
        # Reconstruct pixel-space polygon from mm vertices via inverse mapping.
        # We don't have the inverse mapping directly, so we use the fact that
        # the original detection already has pixel data.  The MetricPieceObservation
        # only carries mm vertices, so we reconstruct a pixel-space approximation
        # by treating the mm shape as directly proportional (same aspect).
        # For texture/corner extraction, we use the original frame with the
        # detected contour from the pixel-space detector output.
        #
        # Since we only have mm vertices, we build a pixel mask by drawing the
        # mm polygon scaled to the detection region.  In practice the caller
        # should provide pixel-space data alongside observations.
        pass  # See _extract_one below

    # This is a placeholder – the real implementation follows.
    raise NotImplementedError(
        "extract_poker_pieces requires pixel-space contour data; "
        "use extract_poker_pieces_with_pixel_data instead"
    )


def extract_poker_pieces_with_pixel_data(
    frame_bgr: np.ndarray,
    observations: Sequence[MetricPieceObservation],
    piece_contours_px: Sequence[np.ndarray],
    piece_masks_px: Sequence[np.ndarray],
    params: PokerSolverParams,
    piece_vertices_px: Sequence[np.ndarray] | None = None,
) -> List[PokerPiece]:
    """Build PokerPiece list using pre-computed pixel-space contours/masks.

    Args:
        frame_bgr: Original 640x480 BGR frame.
        observations: MetricPieceObservation list (mm-space pieces).
        piece_contours_px: Raw pixel contours from the detector, one per piece.
        piece_masks_px: Per-piece binary masks (same size as frame).
        params: Solver parameters for texture sampling.
        piece_vertices_px: Pixel vertices that were mapped into
            observations.vertices_mm. When present, these preserve the
            physical vertex index across pixel and metric spaces.

    Returns:
        List of PokerPiece with edges, ink points, and pixel data attached.
    """
    if len(observations) != len(piece_contours_px):
        raise ValueError(
            f"Mismatch: {len(observations)} observations vs "
            f"{len(piece_contours_px)} contours"
        )
    if len(piece_masks_px) != len(observations):
        raise ValueError(
            f"Mismatch: {len(observations)} observations vs "
            f"{len(piece_masks_px)} masks"
        )
    if piece_vertices_px is not None and len(piece_vertices_px) != len(observations):
        raise ValueError(
            f"Mismatch: {len(observations)} observations vs "
            f"{len(piece_vertices_px)} vertex sets"
        )

    result: List[PokerPiece] = []
    for index, (obs, contour_px, mask_px) in enumerate(
        zip(observations, piece_contours_px, piece_masks_px)
    ):
        vertices_px = None
        if piece_vertices_px is not None:
            vertices_px = piece_vertices_px[index]
        piece = _build_one_poker_piece(
            frame_bgr, obs, contour_px, mask_px, params, vertices_px
        )
        result.append(piece)
    return result


def _polygon_pair_for_metric_vertices(
    contour_px: np.ndarray,
    perimeter_px: float,
    vertices_mm: np.ndarray,
    vertices_px: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return pixel vertices with the same physical order as vertices_mm."""

    if vertices_px is not None:
        try:
            polygon_px = np.asarray(vertices_px, dtype=np.float32).reshape(-1, 2)
        except (TypeError, ValueError):
            polygon_px = np.empty((0, 2), dtype=np.float32)
        if len(polygon_px) == len(vertices_mm) and len(polygon_px) >= 3:
            return _simplify_paired_polygon_vertices(
                polygon_px,
                np.asarray(vertices_mm, dtype=np.float32).reshape(-1, 2),
            )

    polygon_px = _approx_contest_polygon(contour_px, perimeter_px)
    polygon_px = polygon_px.reshape(-1, 2).astype(np.float32)
    polygon_px = _order_polygon_clockwise(polygon_px)
    polygon_px = _simplify_short_polygon_edges(polygon_px)
    polygon_px = _merge_near_collinear_vertices(polygon_px)
    return polygon_px, np.asarray(vertices_mm, dtype=np.float32).reshape(-1, 2)


def _simplify_paired_polygon_vertices(
    polygon_px: np.ndarray,
    vertices_mm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop pixel/mm vertex pairs that are clearly tiny contour artifacts."""

    px = np.asarray(polygon_px, dtype=np.float32).reshape(-1, 2)
    mm = np.asarray(vertices_mm, dtype=np.float32).reshape(-1, 2)
    if len(px) != len(mm):
        return px, mm
    changed = True
    while changed and len(px) > 4:
        changed = False
        vectors = np.roll(px, -1, axis=0) - px
        lengths = np.linalg.norm(vectors, axis=1)
        perimeter = float(np.sum(lengths))
        edge_index = int(np.argmin(lengths))
        threshold = max(10.0, perimeter * 0.055)
        if float(lengths[edge_index]) < threshold:
            delete_first = edge_index
            delete_second = (edge_index + 1) % len(px)
            first_score = _paired_delete_score(px, delete_first)
            second_score = _paired_delete_score(px, delete_second)
            delete_index = delete_first if first_score <= second_score else delete_second
            px = np.delete(px, delete_index, axis=0)
            mm = np.delete(mm, delete_index, axis=0)
            changed = True
            continue

        for index, vertex in enumerate(px):
            previous = px[(index - 1) % len(px)] - vertex
            following = px[(index + 1) % len(px)] - vertex
            previous_length = float(np.linalg.norm(previous))
            following_length = float(np.linalg.norm(following))
            denom = max(previous_length * following_length, 1e-6)
            angle = math.degrees(
                math.acos(
                    float(np.clip(np.dot(previous, following) / denom, -1.0, 1.0))
                )
            )
            short_ratio = min(previous_length, following_length) / max(perimeter, 1.0)
            if angle >= 155.0 and short_ratio <= 0.12:
                px = np.delete(px, index, axis=0)
                mm = np.delete(mm, index, axis=0)
                changed = True
                break
    return px, mm


def _paired_delete_score(polygon_px: np.ndarray, delete_index: int) -> float:
    candidate = np.delete(polygon_px, delete_index, axis=0)
    original_area = max(abs(float(cv2.contourArea(polygon_px))), 1.0)
    candidate_area = abs(float(cv2.contourArea(candidate.astype(np.float32))))
    area_loss = abs(original_area - candidate_area) / original_area
    lengths = np.linalg.norm(np.roll(candidate, -1, axis=0) - candidate, axis=1)
    short_penalty = float(np.min(lengths)) / max(float(np.median(lengths)), 1.0)
    return area_loss * 2.0 - short_penalty * 0.2


def _build_one_poker_piece(
    frame_bgr: np.ndarray,
    obs: MetricPieceObservation,
    contour_px: np.ndarray,
    mask_px: np.ndarray,
    params: PokerSolverParams,
    vertices_px: np.ndarray | None = None,
) -> PokerPiece:
    """Build a single PokerPiece from pixel data + metric observation."""

    # --- Pixel-space processing ---
    perimeter_px = cv2.arcLength(contour_px, True)
    polygon_px, mm_vertices = _polygon_pair_for_metric_vertices(
        contour_px,
        perimeter_px,
        obs.vertices_mm,
        vertices_px,
    )

    centroid_px = _contour_center(contour_px)
    area_px = float(cv2.contourArea(contour_px))

    # --- Extract edges with texture descriptors ---
    edges: List[PokerEdgeFeature] = []
    n_vertices = len(polygon_px)
    for i in range(n_vertices):
        p0_px = polygon_px[i]
        p1_px = polygon_px[(i + 1) % n_vertices]
        vec_px = p1_px - p0_px
        length_px = float(np.linalg.norm(vec_px))
        angle_deg = _normalize_angle_deg(
            math.degrees(math.atan2(float(vec_px[1]), float(vec_px[0])))
        )

        if length_px < 1.0:
            continue

        descriptor = _descriptor_for_edge(
            frame_bgr, mask_px, centroid_px, p0_px, p1_px, params
        )

        # Also compute mm-space endpoints. Since we have MetricPieceObservation
        # with mm vertices, we use the same vertex indices to get mm coords.
        vertices_mm = mm_vertices
        if i < len(vertices_mm) and (i + 1) % n_vertices < len(vertices_mm):
            p0_mm = vertices_mm[i].astype(np.float32)
            p1_mm = vertices_mm[(i + 1) % n_vertices].astype(np.float32)
            length_mm = float(np.linalg.norm(p1_mm - p0_mm))
        else:
            # Fallback: use pixel coords directly (should not happen if
            # detector and mapper agree on vertex count)
            p0_mm = p0_px.copy()
            p1_mm = p1_px.copy()
            length_mm = length_px

        edges.append(
            PokerEdgeFeature(
                piece_id=obs.instance_id,
                edge_id=len(edges),
                p0_mm=p0_mm,
                p1_mm=p1_mm,
                length_mm=length_mm,
                angle_deg=angle_deg,
                descriptor=descriptor,
            )
        )

    # --- Extract ink points ---
    ink_px = _extract_ink_points(frame_bgr, mask_px)

    # --- Convert ink points to mm (approximate via bounding-box scale) ---
    # Use the ratio of mm perimeter to pixel perimeter for scaling
    mm_perimeter = float(
        np.sum(
            np.linalg.norm(
                np.roll(mm_vertices, -1, axis=0) - mm_vertices, axis=1
            )
        )
    )
    scale = mm_perimeter / max(perimeter_px, 1.0)
    if len(ink_px) > 0:
        center_px_arr = centroid_px.reshape(1, 2)
        center_mm_arr = np.array(obs.centroid_mm, dtype=np.float32).reshape(1, 2)
        ink_mm = (ink_px - center_px_arr) * scale + center_mm_arr
    else:
        ink_mm = np.empty((0, 2), dtype=np.float32)

    return PokerPiece(
        instance_id=obs.instance_id,
        vertices_mm=mm_vertices,
        centroid_mm=obs.centroid_mm,
        grip_point_mm=obs.grip_point_mm,
        edges=edges,
        ink_points_mm=ink_mm,
        contour_px=contour_px,
        polygon_px=polygon_px,
        centroid_px=centroid_px,
        area_px=area_px,
    )
