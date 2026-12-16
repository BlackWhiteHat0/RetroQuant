"""文字保護模組的測試。

大部分測試用假的偵測器，不需要安裝 PaddleOCR；最後一個測試會用真的 PP-OCRv5，沒裝就自動跳過。
執行：在 repo 根目錄 `python -m pytest tests/test_text.py -v`
"""

import cv2
import numpy as np
import pytest

from retroquant.core.text import TextDetector, TextResult, stroke_weight_map


def box(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


def page(h=200, w=400, bg=245, fg=20, text="Hello 123"):
    """淺底深字的測試圖，字在 (30,60)～大約 (300,110)。"""
    img = np.full((h, w, 3), bg, np.uint8)
    cv2.putText(img, text, (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (fg, fg, fg), 4)
    return img


def fixed(*polys):
    return lambda img: [p.copy() for p in polys]


# ---------------------------------------------------------------- 基本輸出

def test_shape_dtype_range():
    img = page()
    res = TextDetector(backend=fixed(box(20, 50, 320, 120))).analyze(img)
    assert isinstance(res, TextResult)
    assert res.T.shape == img.shape[:2]
    assert res.T.dtype == np.float32
    assert 0.0 <= res.T.min() and res.T.max() <= 1.0
    assert res.ok and res.error is None
    assert len(res.boxes) == 1 and res.boxes[0].dtype == np.int32


def test_no_text_gives_zero_map():
    res = TextDetector(backend=fixed()).analyze(page())
    assert res.ok
    assert not res.T.any()
    assert res.box_ratio == 0.0 and res.stroke_ratio == 0.0


def test_text_map_shortcut_matches_analyze():
    det = TextDetector(backend=fixed(box(20, 50, 320, 120)))
    img = page()
    np.testing.assert_array_equal(det.text_map(img), det.analyze(img).T)


# ---------------------------------------------------------------- 出錯保護

def test_backend_error_does_not_crash():
    def boom(img):
        raise RuntimeError("模型壞了")

    img = page()
    res = TextDetector(backend=boom).analyze(img)
    assert not res.ok
    assert "模型壞了" in res.error
    assert res.T.shape == img.shape[:2] and not res.T.any()


def test_missing_paddle_is_reported_once(monkeypatch):
    import retroquant.core.text as text_mod

    calls = []

    def fake_loader(name):
        calls.append(name)
        raise ImportError("No module named 'paddleocr'")

    monkeypatch.setattr(text_mod, "paddle_backend", fake_loader)
    det = TextDetector()
    r1, r2 = det.analyze(page()), det.analyze(page())
    assert not r1.ok and not r2.ok
    assert "paddleocr" in r1.error
    assert len(calls) == 1          # 載入失敗後不會每張圖都重試


@pytest.mark.parametrize("bad", [
    np.zeros((10, 10), np.uint8),            # 灰階
    np.zeros((10, 10, 4), np.uint8),         # RGBA
    np.zeros((10, 10, 3), np.float32),       # 不是 uint8
])
def test_invalid_input_raises(bad):
    with pytest.raises(ValueError):
        TextDetector(backend=fixed()).analyze(bad)


# ---------------------------------------------------------------- 筆畫加權

def test_strokes_weigh_more_than_box_background():
    img = page()
    T, box_mask, stroke = stroke_weight_map(img, [box(20, 50, 320, 120)], blur_sigma=0)
    ink = (img[..., 0] < 128)
    assert T[ink].min() == pytest.approx(1.0)                    # 筆畫 = 1
    blank_in_box = box_mask & ~stroke
    assert blank_in_box.any()
    assert np.allclose(T[blank_in_box], 0.3)                     # 框內空白 = box_floor
    assert not T[~box_mask & ~stroke].any()                      # 框外 = 0


def test_light_text_on_dark_board():
    """黑板：淺色粉筆字在深色底，筆畫是「亮」的那群。"""
    img = page(bg=40, fg=230)
    T, box_mask, stroke = stroke_weight_map(img, [box(20, 50, 320, 120)], blur_sigma=0, dilate_px=0)
    g = img[..., 0]
    assert stroke[(g > 200) & box_mask].all()        # 明顯是粉筆的像素都是筆畫
    assert not stroke[(g < 60) & box_mask].any()     # 明顯是黑板的像素都不是
    # 字的反鋸齒邊緣（介於中間的灰）由 dilate_px 外擴來保護，這裡不檢查


def test_low_contrast_box_is_fully_protected():
    img = np.full((100, 100, 3), 128, np.uint8)
    img[40:60, 20:80] = 135                                      # 對比只有 7，分不出筆畫
    T, box_mask, stroke = stroke_weight_map(img, [box(10, 30, 90, 70)], blur_sigma=0, dilate_px=0)
    assert stroke[box_mask].all()
    assert np.allclose(T[box_mask], 1.0)


def test_box_floor_zero_keeps_only_strokes():
    img = page()
    T, box_mask, stroke = stroke_weight_map(img, [box(20, 50, 320, 120)], box_floor=0.0, blur_sigma=0)
    assert not T[~stroke].any()


def test_stroke_area_smaller_than_box_area():
    """框偏大時（實驗裡黑板整行公式框成一個框），筆畫應該明顯小於框。"""
    res = TextDetector(backend=fixed(box(10, 40, 390, 130))).analyze(page())
    assert 0 < res.stroke_ratio < res.box_ratio


# ---------------------------------------------------------------- 座標換算

def test_large_image_is_downscaled_and_boxes_mapped_back():
    seen = {}

    def backend(img):
        seen["shape"] = img.shape
        return [box(100, 50, 300, 150)]           # 縮小後的座標

    big = np.full((1000, 2000, 3), 255, np.uint8)
    det = TextDetector(backend=backend, max_side=1000)
    res = det.analyze(big)
    assert seen["shape"] == (500, 1000, 3)        # 偵測時長邊縮到 1000
    x, y, w, h = cv2.boundingRect(res.boxes[0])
    assert (x, y) == (200, 100) and (x + w - 1, y + h - 1) == (600, 300)   # 換回原圖座標（×2）
    assert res.T.shape == (1000, 2000)


def test_boxes_outside_image_are_clipped():
    img = page()
    res = TextDetector(backend=fixed(box(-50, -20, 1000, 90))).analyze(img)
    b = res.boxes[0]
    assert b[:, 0].min() >= 0 and b[:, 0].max() <= img.shape[1] - 1
    assert b[:, 1].min() >= 0 and b[:, 1].max() <= img.shape[0] - 1


def test_tiny_boxes_are_dropped():
    res = TextDetector(backend=fixed(box(10, 10, 12, 12), box(20, 50, 320, 120))).analyze(page())
    assert len(res.boxes) == 1


# ---------------------------------------------------------------- 真的 PP-OCRv5（沒裝就跳過）

def test_real_ppocr_finds_text():
    pytest.importorskip("paddleocr")
    img = np.full((300, 900, 3), 250, np.uint8)
    cv2.putText(img, "RetroQuant 2026", (40, 180), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (10, 10, 10), 6)
    res = TextDetector().analyze(img)
    assert res.ok, res.error
    assert res.boxes, "應該至少找到一個文字框"
    ink = img[..., 0] < 128
    assert res.T[ink].mean() > 0.8                # 大部分筆畫都被保護到
