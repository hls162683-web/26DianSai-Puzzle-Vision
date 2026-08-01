import cv2
import numpy as np

from piece_vision.poker_corner_matcher import (
    _parse_tesseract_tsv,
    _rank_crop_component_count,
)


def test_parse_tesseract_tsv_accepts_playing_card_rank():
    output = (
        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\t"
        "left\ttop\twidth\theight\tconf\ttext\n"
        "5\t1\t1\t1\t1\t1\t0\t0\t20\t30\t91.5\t10\n"
    )

    assert _parse_tesseract_tsv(output) == ("10", 0.915)


def test_parse_tesseract_tsv_rejects_suit_noise():
    output = (
        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\t"
        "left\ttop\twidth\theight\tconf\ttext\n"
        "5\t1\t1\t1\t1\t1\t0\t0\t20\t30\t97.0\t<>\n"
    )

    assert _parse_tesseract_tsv(output) == ("", 0.0)


def test_rank_corner_requires_rank_and_suit_components():
    suit_only = np.zeros((120, 80), dtype=np.uint8)
    cv2.circle(suit_only, (40, 70), 10, 255, -1)
    rank_and_suit = suit_only.copy()
    cv2.rectangle(rank_and_suit, (15, 15), (22, 48), 255, -1)

    assert _rank_crop_component_count(suit_only) == 1
    assert _rank_crop_component_count(rank_and_suit) == 2
