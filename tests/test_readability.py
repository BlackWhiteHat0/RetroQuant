"""文字可讀性指標的測試。大部分用假的偵測與辨識；最後一個用真的 PP-OCRv5，沒裝就跳過。"""

import cv2
import numpy as np
import pytest

from retroquant.core.text import TextDetector
from retroquant.eval.readability import (
    ReadabilityScorer, char_accuracy, crop_polygon, edit_distance, normalize,
)

TEXT = "RetroQuant2026"


def box(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


def fake_detector(*polys):
    return TextDetector(backend=lambda img: [p.copy() for p in polys])


def contrast_reader(crops):
    """假的辨識器：裁切區的對比越高，讀出越多字（對比 ≥ 60 就全部讀對）。"""
    out = []
    for c in crops:
        n = int(round(len(TEXT) * min(1.0, float(c.std()) / 60.0)))
        out.append((TEXT[:n], 0.99 if n else 0.1))
    return out


def page():
    img = np.full((120, 400, 3), 240, np.uint8)
    cv2.putText(img, "Hello 2026", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (10, 10, 10), 4)
    return img


# ---------------------------------------------------------------- 字串

@pytest.mark.parametrize("a,b,d", [
    ("", "", 0), ("abc", "", 3), ("", "abc", 3), ("abc", "abc", 0),
    ("kitten", "sitting", 3), ("黑板公式", "黑扳公式", 1), ("ab", "ba", 2),
])
def test_edit_distance(a, b, d):
    assert edit_distance(a, b) == d
    assert edit_distance(b, a) == d


def test_char_accuracy():
    assert char_accuracy("abcd", "abcd") == 1.0
    assert char_accuracy("abcd", "abxd") == 0.75
    assert char_accuracy("abcd", "") == 0.0
    assert char_accuracy("ab", "abcdefgh") == 0.0          # 多讀出一堆亂字也不會變負數
    assert char_accuracy("", "anything") == 1.0
    assert char_accuracy("a b c", "abc") == 1.0             # 空白不算


def test_normalize_strips_all_whitespace():
    assert normalize(" a\tb \n c ") == "abc"


# ---------------------------------------------------------------- 裁切

def test_crop_axis_aligned_box():
    img = np.zeros((100, 200, 3), np.uint8)
    img[20:40, 50:150] = 255
    crop = crop_polygon(img, box(50, 20, 150, 40))
    assert crop.shape[:2] == (20, 100)
    assert crop.mean() > 240


def test_crop_point_order_does_not_matter():
    img = np.random.default_rng(0).integers(0, 255, (100, 200, 3), dtype=np.uint8)
    b = box(30, 10, 130, 50)
    np.testing.assert_array_equal(crop_polygon(img, b), crop_polygon(img, b[[2, 3, 0, 1]]))


def test_crop_vertical_text_is_rotated():
    img = np.zeros((200, 100, 3), np.uint8)
    crop = crop_polygon(img, box(40, 10, 60, 190))          # 高 180、寬 20
    assert crop.shape[1] > crop.shape[0]


def test_crop_polygon_with_more_than_4_points():
    img = np.zeros((100, 200, 3), np.uint8)
    poly = np.array([[10, 10], [100, 10], [190, 12], [190, 40], [100, 40], [10, 38]], np.float32)
    crop = crop_polygon(img, poly)
    assert crop.ndim == 3 and crop.shape[1] > crop.shape[0]


# ---------------------------------------------------------------- 計分

def test_identical_image_scores_perfect():
    img = page()
    s = ReadabilityScorer(fake_detector(box(10, 30, 300, 100)), contrast_reader)
    ref = s.reference(img)
    r = s.score(ref, img)
    assert r.accuracy == 1.0 and r.exact == 1.0
    assert r.n_boxes == 1 and r.n_chars == len(TEXT)


def test_washed_out_text_scores_lower():
    img = page()
    s = ReadabilityScorer(fake_detector(box(10, 30, 300, 100)), contrast_reader)
    ref = s.reference(img)
    faded = (img.astype(np.float32) * 0.15 + 200).astype(np.uint8)   # 對比降到很低
    blank = np.full_like(img, 240)
    a_faded, a_blank = s.score(ref, faded).accuracy, s.score(ref, blank).accuracy
    assert 0.0 < a_faded < 1.0
    assert a_blank == 0.0


def test_low_confidence_reference_is_skipped():
    def unsure(crops):
        return [("???", 0.2) for _ in crops]
    s = ReadabilityScorer(fake_detector(box(10, 30, 300, 100)), unsure)
    ref = s.reference(page())
    assert ref.boxes == [] and ref.skipped == 1
    r = s.score(ref, page())
    assert np.isnan(r.accuracy) and r.n_chars == 0


def test_accuracy_is_weighted_by_length():
    """長的框讀對、短的框讀錯：整體分數應該接近長框的分數。"""
    answers = iter([("ABCDEFGHIJ", 0.99), ("XY", 0.99),    # 原圖
                    ("ABCDEFGHIJ", 0.99), ("", 0.1)])       # 壓縮後
    s = ReadabilityScorer(fake_detector(box(0, 0, 100, 20), box(0, 40, 30, 60)),
                          lambda crops: [next(answers) for _ in crops])
    ref = s.reference(page())
    r = s.score(ref, page())
    assert r.accuracy == pytest.approx(10 / 12)
    assert r.exact == 0.5


def test_size_mismatch_raises():
    s = ReadabilityScorer(fake_detector(box(10, 30, 300, 100)), contrast_reader)
    ref = s.reference(page())
    with pytest.raises(ValueError):
        s.score(ref, np.zeros((10, 10, 3), np.uint8))


# ---------------------------------------------------------------- 真的 PP-OCRv5（沒裝就跳過）

def test_real_ppocr_reads_rendered_text():
    pytest.importorskip("paddleocr")
    img = np.full((200, 900, 3), 250, np.uint8)
    cv2.putText(img, "RETRO QUANT 2026", (30, 130), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (10, 10, 10), 6)
    s = ReadabilityScorer()
    ref = s.reference(img)
    assert ref.boxes, "原圖應該至少認得一個框"
    assert s.score(ref, img).accuracy > 0.95                 # 同一張圖應該幾乎完全一致
    blank = np.full_like(img, 250)
    assert s.score(ref, blank).accuracy < 0.3                # 字被抹掉就讀不出來
