"""Poker-card corner-mark (rank/suit) pairing – ported from E-puzzle-2026."""

from __future__ import annotations

import itertools
import math
import re
import shutil
import subprocess
from functools import lru_cache
from typing import List, Optional

import cv2
import numpy as np

from piece_vision.poker_types import (
    PokerPiece,
    PokerSolverParams,
    RankCornerCandidate,
)


# ---------------------------------------------------------------------------
# Corner crop extraction
# ---------------------------------------------------------------------------

def _rank_corner_crop(
    frame_bgr: np.ndarray,
    piece: PokerPiece,
    vertex_index: int,
    axis_x: np.ndarray,
    axis_y: np.ndarray,
    card_width_mm: float,
) -> np.ndarray:
    """Rectify the narrow rank/suit strip beside one physical card corner.

    Uses pixel-space polygon for affine warp; mm card_width is converted
    to pixel scale via piece area ratio.
    """
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    # card_width_mm is historically misnamed: the caller derives this pixel
    # width from the total area of every fragment. Using one fragment's area
    # clips the zero from a two-character rank such as "10".
    piece_width_px = math.sqrt(piece.area_px / 1.4)
    card_width_px = max(piece_width_px, float(card_width_mm))
    width = max(18.0, card_width_px * 0.27)
    height = max(34.0, card_width_px * 0.48)
    scale = 4

    corner = piece.polygon_px[vertex_index].astype(np.float32)
    src = np.float32(
        [corner, corner + axis_x * width, corner + axis_y * height]
    )
    dst = np.float32(
        [[0, 0], [width * scale, 0], [0, height * scale]]
    )
    affine = cv2.getAffineTransform(src, dst)
    out_size = (
        max(2, int(round(width * scale))),
        max(2, int(round(height * scale))),
    )
    crop = cv2.warpAffine(
        gray, affine, out_size, flags=cv2.INTER_AREA, borderValue=255
    )

    # Build pixel-space piece mask for source region
    h, w = gray.shape[:2]
    source_mask = np.zeros((h, w), dtype=np.uint8)
    contour_int = piece.contour_px.astype(np.int32)
    if contour_int.ndim == 2:
        contour_int = contour_int.reshape(-1, 1, 2)
    cv2.fillPoly(source_mask, [contour_int], 255)
    crop_mask = cv2.warpAffine(
        source_mask, affine, out_size, flags=cv2.INTER_NEAREST, borderValue=0
    )
    crop[crop_mask == 0] = 255

    _, ink = cv2.threshold(
        crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    inside = cv2.erode(crop_mask, np.ones((7, 7), dtype=np.uint8))
    ink[inside == 0] = 0

    source_ink = ink.copy()

    # Remove components connected to crop border (colored mat slivers)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (ink > 0).astype(np.uint8), connectivity=8
    )
    border_labels = np.unique(
        np.concatenate(
            [
                labels[:3, :].ravel(),
                labels[-3:, :].ravel(),
                labels[:, :3].ravel(),
                labels[:, -3:].ravel(),
            ]
        )
    )
    for label in border_labels:
        if 0 < label < component_count:
            ink[labels == label] = 0

    # Face-card fallback: restore border components with deep interior
    if np.count_nonzero(ink) / max(float(ink.size), 1.0) < 0.012:
        margin = min(8, max(3, min(ink.shape) // 8))
        deep_interior = np.zeros_like(ink, dtype=bool)
        deep_interior[margin:-margin, margin:-margin] = True
        for label in border_labels:
            if not 0 < label < component_count:
                continue
            component = labels == label
            area = int(stats[label, cv2.CC_STAT_AREA])
            deep_area = int(np.count_nonzero(component & deep_interior))
            if area >= 20 and deep_area / max(float(area), 1.0) >= 0.35:
                ink[component & (source_ink > 0)] = 255

    return ink


def _rank_crop_similarity(first: np.ndarray, second: np.ndarray) -> float:
    """Compare identical corner printing while tolerating camera jitter."""
    if first.shape != second.shape:
        second = cv2.resize(
            second, (first.shape[1], first.shape[0])
        )
    first_count = max(int(np.count_nonzero(first)), 1)
    second_count = max(int(np.count_nonzero(second)), 1)
    tolerance = np.ones((7, 7), dtype=np.uint8)
    first_near = cv2.dilate(first, tolerance)
    best = 0.0
    for dx in range(-8, 9, 2):
        for dy in range(-8, 9, 2):
            shifted = cv2.warpAffine(
                second,
                np.float32([[1, 0, dx], [0, 1, dy]]),
                (first.shape[1], first.shape[0]),
            )
            shifted_near = cv2.dilate(shifted, tolerance)
            recall_first = (
                np.count_nonzero(cv2.bitwise_and(first, shifted_near))
                / first_count
            )
            shifted_count = max(int(np.count_nonzero(shifted)), 1)
            recall_second = (
                np.count_nonzero(cv2.bitwise_and(shifted, first_near))
                / shifted_count
            )
            best = max(best, (recall_first + recall_second) * 0.5)
    return float(best)


def _rank_crop_component_count(crop: np.ndarray) -> int:
    """Count printed symbols, rejecting a lone suit/pip as a rank corner."""
    if crop.size == 0:
        return 0
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(
        (crop > 0).astype(np.uint8), connectivity=8
    )
    min_area = max(12, int(round(crop.size * 0.0015)))
    return sum(
        1
        for label in range(1, count)
        if int(stats[label, cv2.CC_STAT_AREA]) >= min_area
    )


_RANK_PATTERN = re.compile(r"JOKER|10|[A2-9JQK]")


def _parse_tesseract_tsv(output: str) -> tuple[str, float]:
    """Return the strongest playing-card rank from Tesseract TSV output."""
    best = ("", 0.0)
    for line in output.splitlines()[1:]:
        fields = line.split("\t")
        if len(fields) < 12:
            continue
        text = re.sub(r"[^A-Z0-9]", "", fields[11].upper())
        match = _RANK_PATTERN.search(text)
        if match is None:
            continue
        try:
            confidence = float(fields[10]) / 100.0
        except ValueError:
            continue
        if confidence > best[1]:
            best = (match.group(0), confidence)
    return best


@lru_cache(maxsize=96)
def _ocr_rank_png(png: bytes, psm: int) -> tuple[str, float]:
    if shutil.which("tesseract") is None:
        return "", 0.0
    try:
        result = subprocess.run(
            [
                "tesseract",
                "stdin",
                "stdout",
                "-l",
                "eng",
                "--psm",
                str(psm),
                "-c",
                "tessedit_char_whitelist=A2345678910JQKER",
                "tsv",
            ],
            input=png,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=0.40,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "", 0.0
    return _parse_tesseract_tsv(result.stdout.decode("utf-8", "replace"))


def _ocr_rank_crop(crop: np.ndarray) -> tuple[str, float]:
    """Read the rank while excluding most of the suit printed below it."""
    if crop.size == 0:
        return "", 0.0
    variants = ((crop, 11),)
    best = ("", 0.0)
    for ink, psm in variants:
        text = np.full(ink.shape, 255, dtype=np.uint8)
        text[ink > 0] = 0
        scale = max(1.0, 112.0 / max(float(text.shape[0]), 1.0))
        text = cv2.resize(
            text,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_NEAREST,
        )
        text = cv2.copyMakeBorder(
            text, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=255
        )
        encoded, payload = cv2.imencode(".png", text)
        if not encoded:
            continue
        candidate = _ocr_rank_png(payload.tobytes(), psm)
        if candidate[1] > best[1]:
            best = candidate
    return best


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------

def detect_rank_corner_pair(
    frame_bgr: np.ndarray,
    pieces: List[PokerPiece],
    params: PokerSolverParams,
) -> Optional[tuple[RankCornerCandidate, RankCornerCandidate]]:
    """Find the repeated rank/suit print at opposite poker-card corners.

    Returns a matched pair of RankCornerCandidate (top-left + bottom-right
    corners) or None if no reliable pair is found.
    """
    pairs = detect_rank_corner_pairs(frame_bgr, pieces, params, max_pairs=1)
    return pairs[0] if pairs else None


def detect_rank_corner_pairs(
    frame_bgr: np.ndarray,
    pieces: List[PokerPiece],
    params: PokerSolverParams,
    *,
    max_pairs: int = 12,
) -> list[tuple[RankCornerCandidate, RankCornerCandidate]]:
    """Return plausible rank/suit corner pairs ordered by visual similarity.

    The top visual match is not always the semantically correct TL/BR pair
    when several fragments contain the same printed rank. The solver applies
    orientation and layout gates after this lightweight ranking.
    """
    if len(pieces) < 2 or len(pieces) > 4 or max_pairs <= 0:
        return []

    total_area = sum(
        max(float(piece.area_px), 1.0) for piece in pieces
    )
    card_width_mm = math.sqrt(total_area / 1.4)

    candidates: List[RankCornerCandidate] = []
    for piece in pieces:
        polygon = piece.polygon_px
        n = len(polygon)
        for vertex_index, corner in enumerate(polygon):
            previous = polygon[(vertex_index - 1) % n] - corner
            following = polygon[(vertex_index + 1) % n] - corner
            previous = previous / max(
                float(np.linalg.norm(previous)), 1e-6
            )
            following = following / max(
                float(np.linalg.norm(following)), 1e-6
            )
            angle = math.degrees(
                math.acos(
                    float(np.clip(np.dot(previous, following), -1.0, 1.0))
                )
            )
            if not 72.0 <= angle <= 108.0:
                continue

            # Preserve handedness: axis order maps to image +x/+y
            if float(np.cross(previous, following)) > 0.0:
                axis_x, axis_y = previous, following
            else:
                axis_x, axis_y = following, previous

            crop = _rank_corner_crop(
                frame_bgr,
                piece,
                vertex_index,
                axis_x,
                axis_y,
                card_width_mm,
            )
            ink_ratio = np.count_nonzero(crop) / max(
                float(crop.size), 1.0
            )
            if (
                0.012 <= ink_ratio <= 0.38
                and _rank_crop_component_count(crop) >= 2
            ):
                candidates.append(
                    RankCornerCandidate(
                        piece_id=piece.instance_id,
                        vertex_index=vertex_index,
                        axis_x=axis_x.astype(np.float32),
                        axis_y=axis_y.astype(np.float32),
                        crop=crop,
                    )
                )

    # Pairwise comparison
    ranked: List[
        tuple[float, RankCornerCandidate, RankCornerCandidate]
    ] = []
    for first, second in itertools.combinations(candidates, 2):
        if first.piece_id == second.piece_id:
            continue
        similarity = _rank_crop_similarity(first.crop, second.crop)
        ranked.append((similarity, first, second))
    ranked.sort(key=lambda item: item[0], reverse=True)

    if not ranked or ranked[0][0] < params.corner_similarity_threshold:
        return []

    best_score, best_first, best_second = ranked[0]
    alternative = max(
        (
            score
            for score, first, second in ranked[1:]
            if {first.piece_id, second.piece_id}
            != {best_first.piece_id, best_second.piece_id}
        ),
        default=0.0,
    )
    visually_unique = bool(
        best_score - alternative >= params.corner_uniqueness_margin
    )

    # OCR is semantic evidence: repeated pips may look identical, but they do
    # not read as A/2-10/J/Q/K/JOKER. A clear visual pair needs only two OCR
    # calls; ambiguous cards inspect up to four corners.
    ocr_by_corner: dict[tuple[int, int], tuple[str, float]] = {}
    if len(pieces) == 4 and not visually_unique:
        ocr_limit = 2 if visually_unique else 4
        for score, first, second in ranked:
            if score < params.corner_similarity_threshold:
                break
            for candidate in (first, second):
                key = (candidate.piece_id, candidate.vertex_index)
                if key not in ocr_by_corner and len(ocr_by_corner) < ocr_limit:
                    ocr_by_corner[key] = _ocr_rank_crop(candidate.crop)
            if len(ocr_by_corner) >= ocr_limit:
                break

    ocr_ranked = []
    for score, first, second in ranked:
        first_ocr = ocr_by_corner.get(
            (first.piece_id, first.vertex_index), ("", 0.0)
        )
        second_ocr = ocr_by_corner.get(
            (second.piece_id, second.vertex_index), ("", 0.0)
        )
        if (
            first_ocr[0]
            and first_ocr[0] == second_ocr[0]
            and min(first_ocr[1], second_ocr[1]) >= 0.35
        ):
            ocr_ranked.append(
                (
                    score + 0.20 * min(first_ocr[1], second_ocr[1]),
                    first,
                    second,
                )
            )
    if ocr_ranked:
        ranked = sorted(ocr_ranked, key=lambda item: item[0], reverse=True)
    elif not visually_unique:
        return []

    pairs: list[tuple[RankCornerCandidate, RankCornerCandidate]] = []
    seen: set[tuple[int, int, int, int]] = set()
    for score, first, second in ranked:
        if score < params.corner_similarity_threshold:
            break
        ordered_key = tuple(
            sorted(
                (
                    (first.piece_id, first.vertex_index),
                    (second.piece_id, second.vertex_index),
                )
            )
        )
        key = (
            ordered_key[0][0],
            ordered_key[0][1],
            ordered_key[1][0],
            ordered_key[1][1],
        )
        if key in seen:
            continue
        seen.add(key)
        first.pair_similarity = score
        second.pair_similarity = score
        pairs.append((first, second))
        if len(pairs) >= max_pairs:
            break
    return pairs
