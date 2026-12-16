"""文字可讀性指標：壓縮後，OCR 還認得幾成的字？

PSNR 只看顏色誤差，不等於字讀不讀得懂。這個指標直接回答「字還看得懂嗎」：

1. 在**原圖**上用 PP-OCR 偵測文字框、辨識每個框的文字，當作參考答案
   （沒有人工標註，所以用原圖的辨識結果當標準；辨識信心太低的框不列入）
2. 在**壓縮後的圖**上，用**同一批框**裁切、再辨識一次
3. 比較兩次辨識的文字：字元正確率 = 1 − 編輯距離 / 參考答案字數

框固定用原圖的，這樣比較的只有「辨識」這一步，不會因為壓縮後偵測到的框不同而混淆。

用法：
    from retroquant.eval.readability import ReadabilityScorer
    scorer = ReadabilityScorer()               # 第一次用到時才載入模型
    ref = scorer.reference(original_u8)        # 原圖只要算一次
    r1 = scorer.score(ref, kmeans_recon_u8)
    r2 = scorer.score(ref, weighted_recon_u8)
    r1.accuracy, r2.accuracy                   # 0～1，越高越好讀
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from retroquant.core.text import TextDetector

DEFAULT_REC_MODEL = "PP-OCRv5_mobile_rec"

# 辨識後端：輸入裁好的文字圖（RGB uint8）清單，輸出同樣長度的 (文字, 信心分數) 清單
Recognizer = Callable[[list[np.ndarray]], list[tuple[str, float]]]


def paddle_recognizer(model_name: str = DEFAULT_REC_MODEL) -> Recognizer:
    """PaddleOCR 3.x 的 TextRecognition。"""
    from paddleocr import TextRecognition

    model = TextRecognition(model_name=model_name)

    def run(crops: list[np.ndarray]) -> list[tuple[str, float]]:
        if not crops:
            return []
        out = []
        for res in model.predict([cv2.cvtColor(c, cv2.COLOR_RGB2BGR) for c in crops], batch_size=8):
            try:
                text, score = res["rec_text"], res["rec_score"]
            except (KeyError, TypeError):
                j = res.json.get("res", {})
                text, score = j.get("rec_text", ""), j.get("rec_score", 0.0)
            out.append((str(text), float(score)))
        return out

    return run


# ---------------------------------------------------------------- 字串比對

def edit_distance(a: str, b: str) -> int:
    """Levenshtein 編輯距離：把 a 改成 b 最少要幾次插入、刪除、替換。"""
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def normalize(s: str) -> str:
    """比對前去掉空白：OCR 對空白的判斷很不穩定，不該影響可讀性分數。"""
    return "".join(s.split())


def char_accuracy(ref: str, hyp: str) -> float:
    """字元正確率 = 1 − 編輯距離 / 參考字數，最低 0。參考為空字串時回傳 1（沒東西可以讀錯）。"""
    ref, hyp = normalize(ref), normalize(hyp)
    if not ref:
        return 1.0
    return max(0.0, 1.0 - edit_distance(ref, hyp) / len(ref))


# ---------------------------------------------------------------- 裁切

def _order_quad(pts: np.ndarray) -> np.ndarray:
    """四個角排成 左上、右上、右下、左下。"""
    pts = pts.astype(np.float32)
    s, d = pts.sum(1), pts[:, 1] - pts[:, 0]
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], np.float32)


def crop_polygon(img: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """把文字框拉正裁切出來（和 PaddleOCR 的做法一樣）。直書（高 ≥ 1.5 倍寬）會轉成橫的。"""
    poly = np.asarray(poly, np.float32).reshape(-1, 2)
    quad = _order_quad(poly if len(poly) == 4 else cv2.boxPoints(cv2.minAreaRect(poly)))
    w = int(round(max(np.linalg.norm(quad[0] - quad[1]), np.linalg.norm(quad[3] - quad[2]))))
    h = int(round(max(np.linalg.norm(quad[0] - quad[3]), np.linalg.norm(quad[1] - quad[2]))))
    w, h = max(w, 1), max(h, 1)
    dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    crop = cv2.warpPerspective(img, cv2.getPerspectiveTransform(quad, dst), (w, h),
                               flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if h >= 1.5 * w:
        crop = np.rot90(crop).copy()
    return crop


# ---------------------------------------------------------------- 計分

@dataclass
class Reference:
    """原圖的辨識結果，當作參考答案。"""
    boxes: list[np.ndarray]
    texts: list[str]
    scores: list[float]
    shape: tuple[int, int]
    skipped: int = 0                     # 因為信心太低或太短而不列入的框數


@dataclass
class ReadabilityResult:
    accuracy: float                      # 依字數加權的字元正確率，0～1；沒有可比對的字時為 nan
    exact: float                         # 完全讀對的框比例；沒有框時為 nan
    n_chars: int                         # 參考答案總字數
    n_boxes: int
    per_box: list[tuple[str, str, float]] = field(default_factory=list)   # (參考, 壓縮後, 正確率)


class ReadabilityScorer:
    """detector：文字偵測（預設 PP-OCRv5 mobile det）；recognizer：文字辨識（預設 PP-OCRv5 mobile rec）。
    測試時兩個都可以換成假的。

    min_ref_score：原圖辨識信心低於這個值的框不列入（參考答案本身就不可靠）。
    min_ref_len：參考文字（去掉空白後）少於這麼多字的框不列入。
    """

    def __init__(
        self,
        detector: TextDetector | None = None,
        recognizer: Recognizer | None = None,
        *,
        rec_model: str = DEFAULT_REC_MODEL,
        min_ref_score: float = 0.5,
        min_ref_len: int = 1,
    ) -> None:
        self.detector = detector or TextDetector()
        self._recognizer = recognizer
        self.rec_model = rec_model
        self.min_ref_score = min_ref_score
        self.min_ref_len = min_ref_len

    def _rec(self) -> Recognizer:
        if self._recognizer is None:
            self._recognizer = paddle_recognizer(self.rec_model)
        return self._recognizer

    def recognize(self, img_u8: np.ndarray, boxes: list[np.ndarray]) -> list[tuple[str, float]]:
        return self._rec()([crop_polygon(img_u8, b) for b in boxes])

    def reference(self, original_u8: np.ndarray) -> Reference:
        """在原圖上偵測並辨識，留下可靠的框當參考答案。偵測或辨識失敗會丟出例外。"""
        boxes = self.detector.detect(original_u8)
        results = self.recognize(original_u8, boxes)
        keep = [
            (b, t, s) for b, (t, s) in zip(boxes, results)
            if s >= self.min_ref_score and len(normalize(t)) >= self.min_ref_len
        ]
        return Reference(
            boxes=[k[0] for k in keep], texts=[k[1] for k in keep], scores=[k[2] for k in keep],
            shape=original_u8.shape[:2], skipped=len(boxes) - len(keep),
        )

    def score(self, ref: Reference, recon_u8: np.ndarray) -> ReadabilityResult:
        """用參考答案的框裁切壓縮後的圖、辨識，算字元正確率。"""
        if recon_u8.shape[:2] != ref.shape:
            raise ValueError(f"壓縮後的圖大小 {recon_u8.shape[:2]} 和原圖 {ref.shape} 不同")
        if not ref.boxes:
            return ReadabilityResult(accuracy=float("nan"), exact=float("nan"), n_chars=0, n_boxes=0)

        hyps = [t for t, _ in self.recognize(recon_u8, ref.boxes)]
        per_box, num, den, exact = [], 0.0, 0, 0
        for r, h in zip(ref.texts, hyps):
            acc = char_accuracy(r, h)
            n = len(normalize(r))
            per_box.append((r, h, acc))
            num += acc * n
            den += n
            exact += normalize(r) == normalize(h)
        return ReadabilityResult(
            accuracy=num / den if den else float("nan"),
            exact=exact / len(per_box),
            n_chars=den, n_boxes=len(per_box), per_box=per_box,
        )
