"""文字保護：找出照片中的文字，輸出文字權重圖 T。

T 會和主體 S、邊緣 E 一起合成權重：W = 1 + αS + βE + γT，
讓色票演算法把顏色優先留給文字，壓縮後字還看得清楚。

模型選擇見 lab/2026-12-02_text-detection-check：PP-OCRv5 mobile（召回 0.99、每張約 0.12 秒）。

PP-OCR 的框常比字大很多（黑板上整行公式框成一個框），如果整個框都給高權重，
顏色會浪費在字與字之間的空白。所以框內再依「筆畫」加權：

    筆畫像素        T = 1
    框內非筆畫      T = box_floor（預設 0.3）
    框外            T = 0

筆畫的找法：每個框內用 Otsu 把像素分成兩群，數量少的那群就是筆畫
（深色字在淺底、淺色粉筆在黑板都適用）。框內對比太低分不出來時，整個框都當成筆畫。

用法：
    from retroquant.core.text import TextDetector
    det = TextDetector()                 # 第一次 analyze 時才載入模型
    res = det.analyze(img_u8)            # img_u8：(H,W,3) uint8 RGB
    res.T            # (H,W) float32，0～1
    res.box_ratio    # 文字框佔畫面的比例，給分類與 Auto-Tuner 用
    res.ok           # False 代表偵測失敗，此時 T 全為 0，壓縮流程照常進行
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

log = logging.getLogger(__name__)

DEFAULT_MODEL = "PP-OCRv5_mobile_det"

# 偵測後端：輸入 RGB uint8 (h,w,3)，輸出多邊形清單，每個是 (k,2) 的 (x,y) 座標（同一張圖的座標）
Backend = Callable[[np.ndarray], list[np.ndarray]]


def paddle_backend(model_name: str = DEFAULT_MODEL) -> Backend:
    """PaddleOCR 3.x 的 TextDetection。需要 paddlepaddle<3.3（3.3.0 在 CPU 上有 bug）。"""
    from paddleocr import TextDetection

    model = TextDetection(model_name=model_name)

    def run(img_rgb: np.ndarray) -> list[np.ndarray]:
        bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)  # PaddleX 用 cv2 讀圖，所以給 BGR
        polys: list[np.ndarray] = []
        for res in model.predict(bgr, batch_size=1):
            try:
                boxes = res["dt_polys"]
            except (KeyError, TypeError):
                boxes = res.json.get("res", {}).get("dt_polys", [])
            polys += [np.asarray(b, np.float32) for b in boxes]
        return polys

    return run


@dataclass
class TextResult:
    T: np.ndarray                                   # (H,W) float32，0～1
    boxes: list[np.ndarray] = field(default_factory=list)  # 原圖座標，每個 (k,2) int32
    box_ratio: float = 0.0                          # 文字框覆蓋畫面的比例
    stroke_ratio: float = 0.0                       # 筆畫像素佔畫面的比例
    ok: bool = True                                 # 偵測是否成功
    error: str | None = None                        # 失敗原因


def stroke_weight_map(
    img_u8: np.ndarray,
    boxes: list[np.ndarray],
    *,
    box_floor: float = 0.3,
    dilate_px: int = 2,
    blur_sigma: float = 1.0,
    min_contrast: int = 20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """依文字框與框內筆畫算出 T。

    回傳 (T, box_mask, stroke_mask)：T 是 (H,W) float32；兩個遮罩是 (H,W) bool。
    dilate_px：筆畫往外擴幾個像素，連字的邊緣一起保護。
    blur_sigma：最後的高斯模糊，讓權重邊界不要太硬；0 表示不模糊。
    min_contrast：框內最亮與最暗差距小於這個值，就分不出筆畫，整個框當成筆畫。
    """
    H, W = img_u8.shape[:2]
    gray = cv2.cvtColor(img_u8, cv2.COLOR_RGB2GRAY)
    box_mask = np.zeros((H, W), bool)
    stroke = np.zeros((H, W), bool)

    for poly in boxes:
        x, y, w, h = cv2.boundingRect(poly.astype(np.int32))
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        m = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(m, [poly.astype(np.int32) - np.array([x0, y0], np.int32)], 1)
        m = m.astype(bool)
        roi = gray[y0:y1, x0:x1]
        vals = roi[m]
        if vals.size < 4:
            continue

        if int(vals.max()) - int(vals.min()) < min_contrast:
            fg = m                                  # 分不出筆畫：整個框都保護
        else:
            thr, _ = cv2.threshold(vals.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            dark = (roi <= thr) & m
            fg = dark if dark.sum() * 2 <= m.sum() else (m & ~dark)   # 數量少的那群是筆畫

        box_mask[y0:y1, x0:x1] |= m
        stroke[y0:y1, x0:x1] |= fg

    if dilate_px > 0 and stroke.any():
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        stroke = cv2.dilate(stroke.astype(np.uint8), k).astype(bool)

    T = np.where(stroke, 1.0, np.where(box_mask, box_floor, 0.0)).astype(np.float32)
    if blur_sigma > 0 and T.any():
        T = np.clip(cv2.GaussianBlur(T, (0, 0), blur_sigma), 0.0, 1.0)
    return T, box_mask, stroke


class TextDetector:
    """文字偵測 + 文字權重圖。模型只載入一次，請重複使用同一個物件。

    backend：測試時可以換成假的偵測函式；None 表示用 PP-OCR（第一次用到時才載入）。
    max_side：偵測前把長邊縮到這個大小（實驗設定 1280）；輸出的 T 和框都會換回原圖大小。
    """

    def __init__(
        self,
        backend: Backend | None = None,
        *,
        model_name: str = DEFAULT_MODEL,
        max_side: int = 1280,
        box_floor: float = 0.3,
        dilate_px: int = 2,
        blur_sigma: float = 1.0,
        min_box_px: int = 4,
    ) -> None:
        self._backend = backend
        self._backend_error: str | None = None
        self.model_name = model_name
        self.max_side = max_side
        self.box_floor = box_floor
        self.dilate_px = dilate_px
        self.blur_sigma = blur_sigma
        self.min_box_px = min_box_px

    def _get_backend(self) -> Backend:
        if self._backend is None:
            if self._backend_error:                  # 載入失敗過就不再重試，避免每張圖都等一次
                raise RuntimeError(self._backend_error)
            try:
                self._backend = paddle_backend(self.model_name)
            except Exception as e:  # noqa: BLE001
                self._backend_error = f"載入 {self.model_name} 失敗：{type(e).__name__}: {e}"
                raise RuntimeError(self._backend_error) from e
        return self._backend

    def detect(self, img_u8: np.ndarray) -> list[np.ndarray]:
        """回傳原圖座標的文字框，每個是 (k,2) int32。偵測失敗會丟出例外。"""
        _check_image(img_u8)
        H, W = img_u8.shape[:2]
        s = min(1.0, self.max_side / max(H, W))
        small = img_u8 if s == 1.0 else cv2.resize(img_u8, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA)

        polys = []
        for p in self._get_backend()(small):
            p = np.asarray(p, np.float32).reshape(-1, 2) / s
            p[:, 0] = np.clip(p[:, 0], 0, W - 1)
            p[:, 1] = np.clip(p[:, 1], 0, H - 1)
            p = p.round().astype(np.int32)
            if len(p) < 3:
                continue
            x, y, w, h = cv2.boundingRect(p)
            if w < self.min_box_px or h < self.min_box_px:
                continue
            polys.append(p)
        return polys

    def analyze(self, img_u8: np.ndarray) -> TextResult:
        """偵測文字並算出 T。偵測失敗時不會丟例外：回傳全 0 的 T、ok=False，讓壓縮流程照常進行。"""
        _check_image(img_u8)
        H, W = img_u8.shape[:2]
        try:
            boxes = self.detect(img_u8)
        except Exception as e:  # noqa: BLE001
            msg = self._backend_error or f"{type(e).__name__}: {e}"
            log.warning("文字偵測失敗，這張圖不做文字保護：%s", msg)
            return TextResult(T=np.zeros((H, W), np.float32), ok=False, error=msg)

        T, box_mask, stroke = stroke_weight_map(
            img_u8, boxes, box_floor=self.box_floor, dilate_px=self.dilate_px, blur_sigma=self.blur_sigma,
        )
        return TextResult(
            T=T, boxes=boxes,
            box_ratio=float(box_mask.mean()), stroke_ratio=float(stroke.mean()),
        )

    def text_map(self, img_u8: np.ndarray) -> np.ndarray:
        """只要 T 的簡寫：(H,W) float32，0～1。"""
        return self.analyze(img_u8).T


def _check_image(img_u8: np.ndarray) -> None:
    if not isinstance(img_u8, np.ndarray) or img_u8.dtype != np.uint8 or img_u8.ndim != 3 or img_u8.shape[2] != 3:
        got = f"{getattr(img_u8, 'dtype', type(img_u8))} {getattr(img_u8, 'shape', '')}"
        raise ValueError(f"需要 (H,W,3) uint8 的 RGB 影像，拿到 {got}")
