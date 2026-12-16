"""預覽正式模組 src/retroquant/core/text.py 算出的文字權重圖 T。

每張圖輸出 outputs/<名稱>/text_map.jpg，左到右三格：
  原圖 + 偵測框 | 舊做法：框塗滿 | 新做法：框內依筆畫加權（T）
T 越亮代表權重越高；框內空白處是暗灰（box_floor = 0.3），筆畫是白色。

用法（在 .venv-paddle 環境，這個資料夾內）：
  python preview_text_map.py              # 全部圖片
  python preview_text_map.py board_01     # 只看名稱含 board_01 的圖
"""

import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))   # 還沒有 pip install -e . 之前先這樣找套件

from retroquant.core.text import TextDetector  # noqa: E402
from run import IMAGES, OUT, fit, imread_rgb, list_images, poly_mask, save  # noqa: E402


def gray3(m: np.ndarray) -> np.ndarray:
    g = (np.clip(m, 0, 1) * 255).astype(np.uint8)
    return np.dstack([g, g, g])


def label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(out, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def main() -> None:
    keyword = sys.argv[1] if len(sys.argv) > 1 else ""
    items = [it for it in list_images() if keyword in it[0]]
    if not items:
        raise SystemExit("找不到圖片。先執行 python fetch_images.py")

    det = TextDetector()
    for stem, path, _ in items:
        img = fit(imread_rgb(path))
        res = det.analyze(img)
        if not res.ok:
            raise SystemExit(f"偵測失敗：{res.error}")
        boxed = img.copy()
        if res.boxes:
            cv2.polylines(boxed, res.boxes, True, (255, 220, 0), 2)
        filled = poly_mask(img.shape, res.boxes).astype(np.float32)
        panels = [
            label(boxed, f"{len(res.boxes)} boxes"),
            label(gray3(filled), f"old: fill boxes {res.box_ratio:.1%}"),
            label(gray3(res.T), f"new: T  strokes {res.stroke_ratio:.1%}  mean {res.T.mean():.1%}"),
        ]
        d = OUT / stem
        d.mkdir(parents=True, exist_ok=True)
        save(d / "text_map.jpg", np.hstack(panels))
        print(f"{stem:16s} 框 {res.box_ratio:6.1%}  筆畫 {res.stroke_ratio:6.1%}  T 平均 {res.T.mean():6.1%}")
    print(f"\n結果在 {OUT}\\<圖名>\\text_map.jpg")


if __name__ == "__main__":
    main()
