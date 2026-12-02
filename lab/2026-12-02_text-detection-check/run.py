"""文字偵測模型比較：找出照片中「文字在哪裡」，輸出文字遮罩 T。

比較的方法（沒安裝的套件會自動跳過）：
  ppocrv6   PaddleOCR 官方 PP-OCRv6 small 偵測器（另一個虛擬環境，見 README §6）
  ppocrv5   PaddleOCR 官方 PP-OCRv5 mobile 偵測器（同上）
  easyocr   EasyOCR 的 CRAFT 偵測器（只做偵測，不做辨識）
  doctr     docTR 的 FAST 偵測器（以單字為單位，主要用英文文件訓練）
  rapidocr  RapidOCR：PaddleOCR 舊版 DB 偵測器轉成 ONNX（選用）
  classic   傳統方法：形態學梯度 + 水平連接 + 輪廓篩選（不用 AI，當對照組）

在不同虛擬環境各跑一次，結果會自動合併到同一份 summary.json（加 --fresh 可重來）。

每張圖輸出到 outputs/<名稱>/：
  original.jpg    原圖
  <方法>.jpg      偵測結果疊在原圖上（紅色＝文字區域，黃框＝偵測框）
  gt.jpg          標準答案（只有合成圖有）
並把統計寫進 outputs/summary.json。

用法：
  python run.py                    # 跑所有已安裝的方法
  python run.py --only easyocr     # 只跑某些方法（可重複）
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
IMAGES = HERE / "images"
OUT = HERE / "outputs"

MAX_SIDE = 1280          # 長邊縮到 1280；文字比主體更需要解析度，所以比上次的 768 大
GT_TOLERANCE_PX = 6      # 算精確率時，標準答案往外擴幾個像素（偵測框通常比字本身大一點）
PHOTO_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------- 讀圖

def imread_rgb(path: Path) -> np.ndarray:
    # 用 imdecode 才能讀含中文的 Windows 路徑
    buf = np.fromfile(str(path), np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"讀不到圖片：{path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def fit(img: np.ndarray, interp=cv2.INTER_AREA) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(1.0, MAX_SIDE / max(h, w))
    if s == 1.0:
        return img
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=interp)


def list_images() -> list[tuple[str, Path, dict]]:
    src_path = IMAGES / "SOURCES.json"
    sources = json.loads(src_path.read_text(encoding="utf-8")) if src_path.exists() else {}
    items = [(Path(n).stem, IMAGES / n, meta) for n, meta in sorted(sources.items()) if (IMAGES / n).exists()]
    my = IMAGES / "my"
    if my.exists():
        for p in sorted(my.iterdir()):
            if p.suffix.lower() in PHOTO_EXT:
                items.append(("my_" + p.stem, p, {"set": "mine"}))
    return items


# ---------------------------------------------------------------- 偵測器
# 每個偵測器：輸入 RGB uint8 (H,W,3)，輸出多邊形清單，每個是 (k,2) 的 int32 座標

class EasyOCRDetector:
    name, label = "easyocr", "EasyOCR（CRAFT）"

    def __init__(self) -> None:
        import easyocr
        # CRAFT 偵測器和語言無關；recognizer=False 就不會下載辨識模型
        self.reader = easyocr.Reader(["en"], gpu=False, recognizer=False, verbose=False)

    def __call__(self, img: np.ndarray) -> list[np.ndarray]:
        horizontal, free = self.reader.detect(
            img, text_threshold=0.7, low_text=0.4, link_threshold=0.4, canvas_size=2560, mag_ratio=1.0,
        )
        polys = [np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) for x0, x1, y0, y1 in horizontal[0]]
        polys += [np.array(p) for p in free[0]]
        return [p.astype(np.int32) for p in polys]


class RapidOCRDetector:
    name, label = "rapidocr", "RapidOCR（PP-OCR DB）"

    def __init__(self) -> None:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError:
            from rapidocr import RapidOCR  # 新版套件名稱
        self.engine = RapidOCR()

    def __call__(self, img: np.ndarray) -> list[np.ndarray]:
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        out = self.engine(bgr, use_det=True, use_cls=False, use_rec=False)
        # 舊版回傳 (結果, 耗時)，新版回傳物件（.boxes）
        res = getattr(out, "boxes", None)
        if res is None and isinstance(out, tuple):
            res = out[0]
        polys = []
        for item in res if res is not None else []:
            arr = np.asarray(item, dtype=object)
            if arr.shape != (4, 2) and len(item) >= 1:   # [框, 文字, 分數] 的格式
                arr = np.asarray(item[0], dtype=object)
            arr = np.asarray(arr, dtype=np.float32)
            if arr.ndim == 2 and arr.shape[1] == 2:
                polys.append(arr.round().astype(np.int32))
        return polys


class _PaddleBase:
    """PaddleOCR 3.x 官方的 TextDetection（PP-OCR 的 DB 偵測器）。
    PaddlePaddle 和 torch 放同一個環境容易衝突，建議在另一個虛擬環境跑（README §6）。"""

    model_name = ""

    def __init__(self) -> None:
        from paddleocr import TextDetection
        self.model = TextDetection(model_name=self.model_name)

    def __call__(self, img: np.ndarray) -> list[np.ndarray]:
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)   # PaddleX 用 cv2 讀圖，所以給 BGR
        polys = []
        for res in self.model.predict(bgr, batch_size=1):
            try:
                boxes = res["dt_polys"]
            except (KeyError, TypeError):
                boxes = res.json.get("res", {}).get("dt_polys", [])
            polys += [np.asarray(b, np.float32).round().astype(np.int32) for b in boxes]
        return polys


class PPOCRv5Detector(_PaddleBase):
    name, label = "ppocrv5", "PP-OCRv5 mobile"
    model_name = "PP-OCRv5_mobile_det"


class PPOCRv6Detector(_PaddleBase):
    name, label = "ppocrv6", "PP-OCRv6 small"
    model_name = "PP-OCRv6_small_det"   # 也有 tiny（更快）、medium（更準）


class DocTRDetector:
    name, label = "doctr", "docTR（FAST）"
    arch = "fast_base"                  # 也可以換 db_mobilenet_v3_large、db_resnet50、linknet_resnet18

    def __init__(self) -> None:
        from doctr.models import detection_predictor
        self.model = detection_predictor(arch=self.arch, pretrained=True, assume_straight_pages=True)

    def __call__(self, img: np.ndarray) -> list[np.ndarray]:
        H, W = img.shape[:2]
        out = self.model([img])[0]      # docTR 吃 RGB uint8
        # 新版回傳 {"words": (N,5)}，舊版直接回傳 (N,5)；每列是 xmin, ymin, xmax, ymax, 分數（0～1 相對座標）
        boxes = out.get("words", next(iter(out.values()), [])) if isinstance(out, dict) else out
        arr = np.asarray(boxes, np.float32)
        if arr.size == 0:
            return []
        polys = []
        for b in arr.reshape(-1, arr.shape[-1]):
            x0, y0, x1, y1 = b[0] * W, b[1] * H, b[2] * W, b[3] * H   # 相對座標 → 像素
            polys.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).round().astype(np.int32))
        return polys


class ClassicDetector:
    name, label = "classic", "傳統方法（形態學）"

    def __call__(self, img: np.ndarray) -> list[np.ndarray]:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        H, W = gray.shape
        grad = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        _, bw = cv2.threshold(grad, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        k = max(9, W // 100)
        conn = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
        contours, _ = cv2.findContours(conn, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polys = []
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if h < 8 or w < 8 or h > H * 0.25 or w < 1.2 * h:
                continue
            fill = cv2.countNonZero(bw[y:y + h, x:x + w]) / (w * h)
            if fill < 0.35:
                continue
            polys.append(np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.int32))
        return polys


DETECTORS = [PPOCRv6Detector, PPOCRv5Detector, EasyOCRDetector, DocTRDetector, RapidOCRDetector, ClassicDetector]
ORDER = {d.name: i for i, d in enumerate(DETECTORS)}


# ---------------------------------------------------------------- 輸出

def poly_mask(shape, polys) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    if polys:
        cv2.fillPoly(m, polys, 1)
    return m.astype(bool)


def overlay(img: np.ndarray, mask: np.ndarray, polys=None) -> np.ndarray:
    out = img.astype(np.float32)
    red = np.array([230, 40, 40], np.float32)
    out[mask] = out[mask] * 0.45 + red * 0.55
    out = out.astype(np.uint8)
    if polys:
        cv2.polylines(out, polys, True, (255, 220, 0), 2)
    return out


def save(path: Path, img: np.ndarray) -> None:
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    buf.tofile(str(path))


def score(pred: np.ndarray, gt: np.ndarray) -> dict:
    """像素層級的召回率／精確率。
    召回率：標準答案的文字像素被蓋到幾成。精確率：偵測區域有幾成落在（外擴後的）標準答案內。"""
    k = 2 * GT_TOLERANCE_PX + 1
    gt_loose = cv2.dilate(gt.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    recall = float((pred & gt).sum() / max(gt.sum(), 1))
    precision = float((pred & gt_loose).sum() / pred.sum()) if pred.sum() else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"recall": round(recall, 4), "precision": round(precision, 4), "f1": round(f1, 4)}


def load_detectors(only: list[str] | None) -> tuple[list, dict]:
    dets, skipped = [], {}
    warm = np.full((64, 256, 3), 255, np.uint8)
    cv2.putText(warm, "warm up", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
    for cls in DETECTORS:
        if only and cls.name not in only:
            continue
        try:
            t0 = time.perf_counter()
            det = cls()
            det(warm)  # 先跑一次，讓第一張圖的計時不包含初始化
            print(f"載入 {cls.label}：{time.perf_counter() - t0:.1f}s")
            dets.append(det)
        except Exception as e:  # noqa: BLE001
            skipped[cls.name] = f"{type(e).__name__}: {e}"
            print(f"跳過 {cls.label}：{skipped[cls.name]}")
    return dets, skipped


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", action="append", choices=[d.name for d in DETECTORS])
    ap.add_argument("--fresh", action="store_true", help="不合併上一次的 summary.json")
    args = ap.parse_args()

    images = list_images()
    if not images:
        raise SystemExit("images/ 是空的。先執行 python fetch_images.py，或把照片放進 images/my/")
    dets, skipped = load_detectors(args.only)
    if not dets:
        raise SystemExit("沒有可用的偵測方法")

    OUT.mkdir(exist_ok=True)
    rows = []
    for stem, path, meta in images:
        img = fit(imread_rgb(path))
        d = OUT / stem
        d.mkdir(parents=True, exist_ok=True)
        save(d / "original.jpg", img)

        gt = None
        if meta.get("gt"):
            g = cv2.imdecode(np.fromfile(str(IMAGES / meta["gt"]), np.uint8), cv2.IMREAD_GRAYSCALE)
            gt = fit(g, cv2.INTER_NEAREST) > 127
            save(d / "gt.jpg", overlay(img, gt))

        row = {"name": stem, "source": meta, "size": [img.shape[1], img.shape[0]], "methods": {}}
        if gt is not None:
            row["gt_ratio"] = round(float(gt.mean()), 4)
        parts = []
        for det in dets:
            t0 = time.perf_counter()
            try:
                polys = det(img)
                err = None
            except Exception as e:  # noqa: BLE001
                polys, err = [], f"{type(e).__name__}: {e}"
            sec = time.perf_counter() - t0
            mask = poly_mask(img.shape, polys)
            save(d / f"{det.name}.jpg", overlay(img, mask, polys))
            m = {"boxes": len(polys), "text_ratio": round(float(mask.mean()), 4), "sec": round(sec, 3)}
            if err:
                m["error"] = err
            if gt is not None:
                m.update(score(mask, gt))
            row["methods"][det.name] = m
            parts.append(f"{det.name} {m['text_ratio']:5.1%} {sec:4.2f}s" + (f" F1 {m['f1']:.2f}" if gt is not None else ""))
        rows.append(row)
        print(f"{stem:16s} " + " | ".join(parts))

    methods = {d.name: d.label for d in dets}
    # 合併上一次的結果：PaddleOCR 在另一個虛擬環境跑，兩邊的結果要能疊在一起
    prev_path = OUT / "summary.json"
    if prev_path.exists() and not args.fresh:
        prev = json.loads(prev_path.read_text(encoding="utf-8"))
        if prev.get("max_side") == MAX_SIDE:
            old_rows = {r["name"]: r for r in prev["images"]}
            for row in rows:
                for k, v in old_rows.get(row["name"], {}).get("methods", {}).items():
                    row["methods"].setdefault(k, v)
            for m in prev["methods"]:
                methods.setdefault(m["name"], m["label"])
            for k, v in prev.get("skipped", {}).items():
                skipped.setdefault(k, v)
    # 每張圖都要有結果，才列為已跑的方法
    names = [n for n in sorted(methods, key=lambda n: ORDER.get(n, 99)) if all(n in r["methods"] for r in rows)]
    for r in rows:
        r["methods"] = {n: r["methods"][n] for n in names}
    skipped = {k: v for k, v in skipped.items() if k not in names}

    summary = {
        "methods": [{"name": n, "label": methods[n]} for n in names],
        "skipped": skipped,
        "max_side": MAX_SIDE,
        "images": rows,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n平均（合成圖有標準答案）：")
    for det in dets:
        ms = [r["methods"][det.name] for r in rows]
        syn = [m for r, m in zip(rows, ms) if "f1" in m]
        line = f"  {det.label:22s} 每張 {np.mean([m['sec'] for m in ms]):.2f}s"
        if syn:
            line += (f"  召回 {np.mean([m['recall'] for m in syn]):.2f}"
                     f"  精確 {np.mean([m['precision'] for m in syn]):.2f}"
                     f"  F1 {np.mean([m['f1'] for m in syn]):.2f}")
        print(line)


if __name__ == "__main__":
    main()
