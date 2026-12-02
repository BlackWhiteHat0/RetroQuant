"""準備測試圖片到 images/。

三種來源：
1. 合成圖（syn_*）：程式畫出黑板、投影片、白板、海報、講義、招牌，同時存下文字位置的標準答案
   （syn_*_gt.png），可以算出每個模型的召回率與精確率。
2. Wikimedia Commons：用關鍵字搜尋含文字的公開照片，作者與授權記錄在 images/SOURCES.json。
   搜尋結果可能隨時間變動；不合適的圖片直接刪掉即可。
3. 自己的照片：放進 images/my/（jpg / png），run.py 會一起處理，不需要跑這支程式。

用法：
  python fetch_images.py              # 合成圖 + Commons
  python fetch_images.py --no-commons # 只產生合成圖（沒有網路時）
"""

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
OUT = HERE / "images"
UA = "RetroQuantLab/0.1 (student project; image fetch)"

# (前綴, 搜尋關鍵字)。每組最多取 PER_QUERY 張
QUERIES = [
    ("board", "blackboard lecture equations"),
    ("whiteboard", "whiteboard notes"),
    ("slide", "lecture presentation slide projector"),
    ("poster", "event poster wall"),
    ("sign", "Taipei street signs"),
    ("notes", "handwritten notes notebook"),
    ("menu", "Taiwan restaurant menu"),
]
PER_QUERY = 4
MIN_WIDTH = 800

# 依序嘗試的中文字型（Windows / macOS / Linux）
CJK_FONTS = [
    "C:/Windows/Fonts/msjh.ttc",
    "C:/Windows/Fonts/msjhbd.ttc",
    "C:/Windows/Fonts/mingliu.ttc",
    "C:/Windows/Fonts/kaiu.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
]


# ---------------------------------------------------------------- Commons

def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def commons_search(query: str, limit: int) -> list[dict]:
    q = urllib.parse.urlencode({
        "action": "query", "format": "json",
        "generator": "search", "gsrsearch": f"filetype:bitmap {query}", "gsrnamespace": 6,
        "gsrlimit": limit * 3,
        "prop": "imageinfo", "iiprop": "url|extmetadata|mime|size",
        "iiextmetadatafilter": "LicenseShortName|Artist", "iiurlwidth": 1280,
    })
    data = json.loads(get("https://commons.wikimedia.org/w/api.php?" + q))
    pages = sorted(data.get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    found = []
    for p in pages:
        ii = (p.get("imageinfo") or [{}])[0]
        if ii.get("mime") != "image/jpeg" or ii.get("width", 0) < MIN_WIDTH:
            continue
        meta = ii.get("extmetadata", {})
        found.append({
            "title": p["title"],
            "url": ii.get("thumburl", ii["url"]),
            "page": ii["descriptionurl"],
            "license": meta.get("LicenseShortName", {}).get("value", "?"),
            "artist": re.sub("<[^>]+>", "", meta.get("Artist", {}).get("value", "?")).strip(),
        })
        if len(found) >= limit:
            break
    return found


def fetch_commons(sources: dict) -> None:
    for prefix, query in QUERIES:
        try:
            hits = commons_search(query, PER_QUERY)
        except Exception as e:  # noqa: BLE001
            print(f"搜尋「{query}」失敗：{e}")
            continue
        for i, meta in enumerate(hits, 1):
            name = f"{prefix}_{i:02d}.jpg"
            if not (OUT / name).exists():
                try:
                    (OUT / name).write_bytes(get(meta["url"]))
                except Exception as e:  # noqa: BLE001
                    print(f"{name} 下載失敗：{e}")
                    continue
                time.sleep(1)  # 對 Wikimedia 客氣一點
            sources[name] = {"set": "commons", "query": query, **meta}
            print(f"{name}: {meta['license']} / {meta['artist'][:40]}")


# ---------------------------------------------------------------- 合成圖

def find_font() -> str | None:
    for f in CJK_FONTS:
        if Path(f).exists():
            return f
    return None


class Canvas:
    """畫文字並記錄每一行的外框，當作標準答案。"""

    def __init__(self, bg: Image.Image, font_path: str | None):
        self.img = bg.convert("RGB")
        self.draw = ImageDraw.Draw(self.img)
        self.gt = Image.new("L", self.img.size, 0)
        self.gdraw = ImageDraw.Draw(self.gt)
        self.font_path = font_path

    def font(self, size: int) -> ImageFont.FreeTypeFont:
        if self.font_path:
            return ImageFont.truetype(self.font_path, size)
        return ImageFont.load_default(size=size)

    def text(self, xy, s: str, size: int, fill) -> None:
        f = self.font(size)
        self.draw.text(xy, s, font=f, fill=fill)
        x0, y0, x1, y1 = self.draw.textbbox(xy, s, font=f)
        self.gdraw.rectangle([x0, y0, x1, y1], fill=255)


def noise_bg(w: int, h: int, base, amp: float, rng, blur: float = 2.0) -> Image.Image:
    n = rng.normal(0, amp, (h, w, 1))
    arr = np.clip(np.array(base, np.float32)[None, None, :] + n, 0, 255).astype(np.uint8)
    return Image.fromarray(arr).filter(ImageFilter.GaussianBlur(blur))


def gradient_bg(w: int, h: int, c0, c1) -> Image.Image:
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    arr = (np.array(c0, np.float32) * (1 - t) + np.array(c1, np.float32) * t)
    return Image.fromarray(np.repeat(arr, w, axis=1).astype(np.uint8))


def finish(c: Canvas, rng, blur: float, noise: float) -> Image.Image:
    """模擬手機拍照：輕微模糊與雜訊。"""
    img = c.img.filter(ImageFilter.GaussianBlur(blur)) if blur else c.img
    arr = np.asarray(img, np.float32) + rng.normal(0, noise, (img.height, img.width, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def make_synthetic(sources: dict) -> None:
    font = find_font()
    zh = font is not None
    if not zh:
        print("找不到中文字型，合成圖只放英文。")
    rng = np.random.default_rng(0)
    W, H = 1280, 960

    def t(zh_text: str, en_text: str) -> str:
        return zh_text if zh else en_text

    scenes = {}

    # 1. 黑板：暗綠底、粉筆字
    c = Canvas(noise_bg(W, H, (38, 70, 52), 10, rng, 3), font)
    c.text((80, 70), t("第三章 線性代數", "Chapter 3  Linear Algebra"), 64, (240, 240, 230))
    lines = [t("定義：Ax = λx", "Definition: Ax = lambda x"), "det(A - λI) = 0",
             t("特徵值 λ1 = 2, λ2 = 5", "eigenvalues l1 = 2, l2 = 5"), t("期中考範圍到 3.4 節", "Midterm covers 3.1 - 3.4")]
    for i, s in enumerate(lines):
        c.text((110, 220 + i * 120), s, 46, (225, 230, 215))
    c.text((820, 760), t("作業 5/12 交", "HW due 5/12"), 40, (250, 220, 120))
    scenes["syn_blackboard"] = (finish(c, rng, 1.2, 6), c.gt, "黑板粉筆字")

    # 2. 投影片：白底、標題列、條列
    bg = Image.new("RGB", (W, H), (250, 250, 248))
    ImageDraw.Draw(bg).rectangle([0, 0, W, 150], fill=(25, 80, 140))
    ImageDraw.Draw(bg).ellipse([900, 420, 1180, 700], fill=(240, 180, 60))
    c = Canvas(bg, font)
    c.text((60, 40), t("影像壓縮簡介", "Intro to Image Compression"), 60, (255, 255, 255))
    for i, s in enumerate([t("• 失真壓縮與無失真壓縮", "• Lossy vs lossless"),
                           t("• 色彩量化：K-Means", "• Color quantization: K-Means"),
                           t("• 位元率 bpp = 位元數 / 像素", "• bpp = bits / pixels"),
                           t("• 評估：PSNR、SSIM", "• Metrics: PSNR, SSIM")]):
        c.text((90, 230 + i * 95), s, 42, (30, 30, 30))
    c.text((60, 880), t("資訊工程學系 專題討論 2026", "CS Seminar 2026"), 26, (120, 120, 120))
    scenes["syn_slide"] = (finish(c, rng, 0.8, 4), c.gt, "投影片（含小字頁尾）")

    # 3. 白板：淺灰、藍紅筆、比較模糊
    c = Canvas(noise_bg(W, H, (232, 234, 236), 5, rng, 4), font)
    c.text((100, 90), t("會議記錄 12/2", "Meeting notes 12/2"), 56, (30, 60, 170))
    for i, s in enumerate([t("A：主體偵測", "A: subject detection"), t("B：加權 VQ", "B: weighted VQ"),
                           t("C：.rq 編解碼", "C: .rq codec")]):
        c.text((130, 240 + i * 100), s, 44, (30, 60, 170))
    c.text((700, 600), t("下週交期中報告！", "Midterm report next week!"), 48, (200, 40, 40))
    scenes["syn_whiteboard"] = (finish(c, rng, 2.0, 5), c.gt, "白板（偏模糊）")

    # 4. 海報：漸層、大標題 + 小字資訊
    c = Canvas(gradient_bg(W, H, (250, 120, 80), (90, 40, 140)), font)
    c.text((90, 120), t("校園音樂祭", "Campus Music Fest"), 120, (255, 255, 255))
    c.text((95, 300), t("12 月 20 日 晚上 7 點  活動中心", "Dec 20  7 PM  Student Center"), 44, (255, 240, 200))
    for i, s in enumerate([t("報名：社團辦公室", "Sign up: club office"), t("洽詢：music@school.edu.tw", "Contact: music@school.edu.tw"),
                           t("主辦：學生會", "Hosted by Student Union")]):
        c.text((95, 700 + i * 48), s, 30, (255, 255, 255))
    scenes["syn_poster"] = (finish(c, rng, 0.6, 4), c.gt, "海報（大標題＋小字）")

    # 5. 講義：密集小字
    c = Canvas(Image.new("RGB", (W, H), (245, 243, 236)), font)
    c.text((70, 50), t("演算法講義 第 7 週", "Algorithms Notes Week 7"), 40, (20, 20, 20))
    body = t("動態規劃把問題拆成重疊的子問題並記錄結果", "Dynamic programming splits problems into overlapping subproblems")
    for i in range(16):
        c.text((70, 130 + i * 48), f"{i + 1:>2}. {body}", 24, (40, 40, 40))
    scenes["syn_handout"] = (finish(c, rng, 0.9, 5), c.gt, "講義（密集小字）")

    # 6. 街景招牌：紋理背景 + 幾塊招牌
    bg = noise_bg(W, H, (120, 115, 105), 40, rng, 1.5)
    d = ImageDraw.Draw(bg)
    boards = [((80, 120, 560, 280), (180, 30, 30)), ((700, 200, 1200, 330), (20, 90, 60)), ((240, 560, 900, 700), (240, 200, 40))]
    for box, col in boards:
        d.rectangle(box, fill=col)
    c = Canvas(bg, font)
    c.text((110, 155), t("老王牛肉麵", "Wang's Noodles"), 72, (255, 240, 200))
    c.text((730, 230), t("便利商店 24H", "Mart 24H"), 60, (255, 255, 255))
    c.text((270, 595), t("文具 影印 裝訂", "Copy & Print"), 70, (30, 30, 30))
    scenes["syn_signs"] = (finish(c, rng, 1.0, 8), c.gt, "街景招牌（紋理背景）")

    for name, (img, gt, desc) in scenes.items():
        img.save(OUT / f"{name}.png")
        gt.save(OUT / f"{name}_gt.png")
        sources[f"{name}.png"] = {"set": "synthetic", "desc": desc, "gt": f"{name}_gt.png",
                                  "font": Path(font).name if font else "default"}
    print(f"合成圖：{len(scenes)} 張（字型 {Path(font).name if font else '內建英文'}）")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-commons", action="store_true", help="不下載 Wikimedia 圖片")
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    (OUT / "my").mkdir(exist_ok=True)
    src_path = OUT / "SOURCES.json"
    sources = json.loads(src_path.read_text(encoding="utf-8")) if src_path.exists() else {}

    make_synthetic(sources)
    if not args.no_commons:
        fetch_commons(sources)

    src_path.write_text(json.dumps(sources, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完成。自己的照片請放進 {OUT / 'my'}")


if __name__ == "__main__":
    main()
