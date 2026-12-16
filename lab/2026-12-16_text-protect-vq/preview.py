"""文字保護對色票的效果：同一張圖、同樣 K 色，比較「一般 K-Means」和「加上文字權重」。

權重：W = (1 + γ·T) / 平均值        （T 來自 src/retroquant/core/text.py）
γ = 0 時 W 全為 1，就是一般 K-Means。

結果放在 outputs/k<K>_g<γ>/，跑完會產生結果網頁 outputs/k<K>_g<γ>/gallery.html：
每張照片並排顯示 原圖 | 文字權重 T | 一般 K-Means | 加文字權重，點圖可放大，
並列出 OCR 在每個文字框讀到的字（原圖／一般／加權）。不同 K、γ 的結果放在不同資料夾，可以互相比較。

終端機也會印出：
  可讀性      OCR 還認得幾成的字（src/retroquant/eval/readability.py），越高越好讀
  筆畫 PSNR   筆畫區域（T > 0.5）的顏色誤差，越高越準
  全圖 PSNR   整張圖的顏色誤差

圖片來源：沿用文字偵測實驗的 images/（先在那邊跑過 fetch_images.py），也可以直接給檔案路徑。

用法（在 .venv-paddle 環境，這個資料夾內）：
  python preview.py                              # 文字偵測實驗的全部圖片，K=4、γ=64
  python preview.py --k 16 --gamma 8             # 換參數
  python preview.py --only board                 # 只跑名稱含 board 的圖
  python preview.py C:\\路徑\\我的照片.jpg        # 指定檔案
  python preview.py --no-ocr                     # 不算可讀性（比較快）
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))      # 還沒有 pip install -e . 之前先這樣找套件

from retroquant.core.text import TextDetector          # noqa: E402
from retroquant.core.weighted_vq import quantize       # noqa: E402
from retroquant.eval.readability import ReadabilityScorer  # noqa: E402
from gallery import write_gallery                     # noqa: E402

TEXT_LAB = ROOT / "lab" / "2026-12-02_text-detection-check" / "images"
OUT = HERE / "outputs"
MAX_SIDE = 1024
PHOTO_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def imread_rgb(path: Path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"讀不到圖片：{path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    s = min(1.0, MAX_SIDE / max(h, w))
    return img if s == 1.0 else cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def psnr(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    d = (a.astype(np.float32) - b.astype(np.float32)) ** 2
    mse = float(d[mask].mean()) if mask is not None else float(d.mean())
    return 99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def list_inputs(paths: list[str], only: str) -> list[Path]:
    if paths:
        return [Path(p) for p in paths]
    found = [p for p in sorted(TEXT_LAB.glob("*")) if p.suffix.lower() in PHOTO_EXT and not p.stem.endswith("_gt")]
    found += [p for p in sorted((TEXT_LAB / "my").glob("*")) if p.suffix.lower() in PHOTO_EXT]
    return [p for p in found if only in p.stem]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*", help="圖片路徑；不給就用文字偵測實驗的 images/")
    ap.add_argument("--k", type=int, default=4, help="色數（預設 4）")
    ap.add_argument("--gamma", type=float, default=64.0, help="文字權重 γ（預設 64，見 README §3.3）")
    ap.add_argument("--only", default="", help="只跑名稱含這段文字的圖")
    ap.add_argument("--no-ocr", action="store_true", help="不算 OCR 可讀性")
    args = ap.parse_args()

    inputs = list_inputs(args.paths, args.only)
    if not inputs:
        raise SystemExit(f"找不到圖片。先到 {TEXT_LAB.parent} 跑 python fetch_images.py，或直接給檔案路徑")

    run_dir = OUT / f"k{args.k}_g{args.gamma:g}"
    run_dir.mkdir(parents=True, exist_ok=True)
    det = TextDetector()
    scorer = None if args.no_ocr else ReadabilityScorer(detector=det)
    print(f"K={args.k}  γ={args.gamma}")
    print(f"{'名稱':16s} {'可讀性 一般→加權':>18s} {'筆畫PSNR 一般→加權':>20s} {'全圖PSNR 一般→加權':>20s}")
    rows = []
    for path in inputs:
        img = imread_rgb(path)
        res = det.analyze(img)
        if not res.ok:
            raise SystemExit(f"文字偵測失敗：{res.error}")
        T = res.T
        W = 1.0 + args.gamma * T
        W = (W / W.mean()).astype(np.float32)

        f = img.astype(np.float32) / 255
        plain = quantize(f, None, args.k)
        weighted = quantize(f, W, args.k)
        r_plain = plain.palette[plain.labels]
        r_weight = weighted.palette[weighted.labels]

        row = {"name": path.stem, "size": [img.shape[1], img.shape[0]],
               "stroke_ratio": res.stroke_ratio, "box_ratio": res.box_ratio,
               "psnr": [psnr(img, r_plain), psnr(img, r_weight)],
               "palette": [plain.palette.tolist(), weighted.palette.tolist()]}
        ink = T > 0.5
        if ink.any():
            row["ink_psnr"] = [psnr(img, r_plain, ink), psnr(img, r_weight, ink)]
        if scorer is not None:
            ref = scorer.reference(img)
            if ref.boxes:
                s0, s1 = scorer.score(ref, r_plain), scorer.score(ref, r_weight)
                row["read"] = [s0.accuracy, s1.accuracy]
                row["n_chars"] = s0.n_chars
                row["boxes"] = [{"ref": a[0], "plain": a[1], "weighted": b[1], "acc": [a[2], b[2]]}
                                for a, b in zip(s0.per_box, s1.per_box)]
            else:
                row["read_note"] = "原圖認不出字"
        rows.append(row)

        read_txt = (f"{row['read'][0]:5.1%} → {row['read'][1]:5.1%}" if "read" in row
                    else row.get("read_note", "—"))
        ink_txt = (f"{row['ink_psnr'][0]:5.1f} → {row['ink_psnr'][1]:5.1f} dB" if "ink_psnr" in row
                   else "沒偵測到文字")
        g0, g1 = row["psnr"]
        print(f"{path.stem:16s} {read_txt:>18s} {ink_txt:>20s} {g0:5.1f} → {g1:5.1f} dB")

        d = run_dir / path.stem
        d.mkdir(exist_ok=True)
        save(d / "original.jpg", img)
        save(d / "text_weight.png", np.dstack([(T * 255).astype(np.uint8)] * 3))
        save(d / "kmeans.png", r_plain)       # 量化結果存 PNG：JPEG 會加上壓縮雜訊，看不出真正的色塊
        save(d / "weighted.png", r_weight)

    print()
    summary = {"k": args.k, "gamma": args.gamma, "rows": rows}
    with_read = [r for r in rows if "read" in r]
    if with_read:
        n = sum(r["n_chars"] for r in with_read)
        summary["read"] = [sum(r["read"][i] * r["n_chars"] for r in with_read) / n for i in (0, 1)]
        summary["n_chars"] = n
        print(f"可讀性（依字數加權）：一般 {summary['read'][0]:.1%} → 加權 {summary['read'][1]:.1%}"
              f"（{len(with_read)} 張、共 {n} 字）")
    gains = [r["ink_psnr"][1] - r["ink_psnr"][0] for r in rows if "ink_psnr" in r]
    if gains:
        summary["ink_gain"] = float(np.mean(gains))
        print(f"筆畫區域 PSNR 平均提升 {summary['ink_gain']:+.2f} dB（{len(gains)} 張有文字）")

    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    page = write_gallery(summary, run_dir)
    print(f"結果網頁：{page}")


def save(path: Path, img: np.ndarray) -> None:
    ext = path.suffix.lower()
    params = [cv2.IMWRITE_JPEG_QUALITY, 90] if ext == ".jpg" else []
    ok, buf = cv2.imencode(ext, cv2.cvtColor(img, cv2.COLOR_RGB2BGR), params)
    buf.tofile(str(path))


if __name__ == "__main__":
    main()
