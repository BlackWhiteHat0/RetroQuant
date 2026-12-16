"""把 preview.py 的結果做成單檔網頁 gallery.html（圖片內嵌，可以直接分享）。

由 preview.py 跑完自動呼叫；也可以單獨重做：
  python gallery.py outputs/k4_g64
"""

import base64
import html
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PANELS = [
    ("original.jpg", "原圖"),
    ("text_weight.png", "文字權重 T"),
    ("kmeans.png", "一般 K-Means"),
    ("weighted.png", "加文字權重"),
]
MAX_W = 1024


def b64(path: Path) -> str:
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    if w > MAX_W:
        img = cv2.resize(img, (MAX_W, round(h * MAX_W / w)), interpolation=cv2.INTER_NEAREST)
    if path.suffix == ".png":                        # 量化結果用 PNG，才看得到真正的色塊
        _, buf = cv2.imencode(".png", img)
        mime = "png"
    else:
        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        mime = "jpeg"
    return f"data:image/{mime};base64," + base64.b64encode(buf.tobytes()).decode()


def pct(x) -> str:
    return "—" if x is None else f"{x:.1%}"


def delta_class(a, b, eps=1e-9) -> str:
    if a is None or b is None:
        return "same"
    return "up" if b > a + eps else "down" if b < a - eps else "same"


def swatches(pal) -> str:
    return "".join(
        f'<span class="sw" style="background:rgb({r},{g},{b})" title="#{r:02x}{g:02x}{b:02x}"></span>'
        for r, g, b in pal
    )


def ocr_table(boxes) -> str:
    if not boxes:
        return ""
    diff = [b for b in boxes if b["plain"] != b["weighted"]]
    rows = []
    for b in boxes:
        c = delta_class(b["acc"][0], b["acc"][1])
        rows.append(
            f'<tr class="{"diff" if b in diff else ""}"><td>{html.escape(b["ref"])}</td>'
            f'<td>{html.escape(b["plain"]) or "<i>（空）</i>"}</td>'
            f'<td class="{c}">{html.escape(b["weighted"]) or "<i>（空）</i>"}</td>'
            f'<td class="num">{b["acc"][0]:.0%} → <span class="{c}">{b["acc"][1]:.0%}</span></td></tr>'
        )
    return f"""
<details{' open' if diff else ''}>
  <summary>OCR 讀到的字（{len(boxes)} 個框，{len(diff)} 個兩邊讀得不一樣）</summary>
  <div class="tablewrap"><table class="ocr">
    <thead><tr><th>原圖（參考答案）</th><th>一般 K-Means</th><th>加文字權重</th><th>正確率</th></tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table></div>
</details>"""


def card(row: dict, run_dir: Path, k: int) -> str:
    d = run_dir / row["name"]
    read = row.get("read")
    c = delta_class(*read) if read else "none"
    figs = "".join(
        f'<figure><img src="{b64(d / f)}" alt="{html.escape(row["name"])} {lab}" data-i="{i}" loading="lazy">'
        f"<figcaption>{lab}</figcaption></figure>"
        for i, (f, lab) in enumerate(PANELS)
    )
    chips = []
    if read:
        chips.append(f'<span class="chip {c}">可讀性 {pct(read[0])} → <b>{pct(read[1])}</b>'
                     f'（{(read[1] - read[0]) * 100:+.1f}）· {row["n_chars"]} 字</span>')
    else:
        chips.append(f'<span class="chip none">{html.escape(row.get("read_note", "未算可讀性"))}</span>')
    if "ink_psnr" in row:
        a, b = row["ink_psnr"]
        chips.append(f'<span class="chip">筆畫 PSNR {a:.1f} → {b:.1f} dB</span>')
    a, b = row["psnr"]
    chips.append(f'<span class="chip">全圖 PSNR {a:.1f} → {b:.1f} dB</span>')
    chips.append(f'<span class="chip">筆畫 {row["stroke_ratio"]:.1%} · 文字框 {row["box_ratio"]:.1%}</span>')
    pal = row["palette"]
    return f"""
<article class="card" data-flag="{c}">
  <header><h3>{html.escape(row["name"])}</h3>{''.join(chips)}</header>
  <div class="strip">{figs}</div>
  <div class="pals">
    <div><span class="pl">一般 K-Means 的 {k} 色</span>{swatches(pal[0])}</div>
    <div><span class="pl">加文字權重的 {k} 色</span>{swatches(pal[1])}</div>
  </div>
  {ocr_table(row.get("boxes"))}
</article>"""


def write_gallery(summary: dict, run_dir: Path) -> Path:
    rows, k, g = summary["rows"], summary["k"], summary["gamma"]
    flags = [delta_class(*r["read"]) if "read" in r else "none" for r in rows]
    count = {f: flags.count(f) for f in ("up", "same", "down", "none")}
    if "read" in summary:
        r0, r1 = summary["read"]
        headline = (f'<div class="big {delta_class(r0, r1)}">{r0:.1%} → {r1:.1%}</div>'
                    f'<div class="sub">OCR 可讀性（依字數加權，{summary["n_chars"]} 字）</div>')
    else:
        headline = '<div class="sub">這次沒有算 OCR 可讀性（--no-ocr）</div>'
    ink = f'筆畫區域 PSNR 平均 {summary["ink_gain"]:+.2f} dB · ' if "ink_gain" in summary else ""
    buttons = "".join(
        f'<button type="button" data-f="{f}" aria-pressed="false">{lab}（{count[f]}）</button>'
        for f, lab in (("up", "加權較好讀"), ("same", "一樣"), ("down", "加權較差"), ("none", "沒有可讀性")) if count[f]
    )
    page = TEMPLATE.format(
        k=k, g=f"{g:g}", n=len(rows), headline=headline, ink=ink, buttons=buttons,
        cards="".join(card(r, run_dir, k) for r in rows),
    )
    out = run_dir / "gallery.html"
    out.write_text(page, encoding="utf-8")
    return out


TEMPLATE = """<!DOCTYPE html>
<html lang="zh-Hant">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>文字保護 · K={k} γ={g}</title>
<style>
:root {{
  --paper:#f5f6f4; --sheet:#fff; --ink:#1c2321; --soft:#5d6964; --rule:#dbe0dc;
  --accent:#1f6f5c; --up:#1d7a46; --up-bg:#e5f3ea; --down:#b3402a; --down-bg:#fbe9e5; --chip:#eef1ef;
  --font:"Noto Sans TC","Microsoft JhengHei","PingFang TC",system-ui,sans-serif;
  --mono:ui-monospace,"Cascadia Mono",Consolas,Menlo,monospace;
}}
@media (prefers-color-scheme: dark) {{
  :root {{ color-scheme:dark; --paper:#131816; --sheet:#1b2220; --ink:#e3e9e6; --soft:#98a59f; --rule:#2c3532;
    --accent:#62c3a7; --up:#7fd3a0; --up-bg:#1a2e22; --down:#f19a85; --down-bg:#33201b; --chip:#232b28; }}
}}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--paper); color:var(--ink); font-family:var(--font); line-height:1.6; }}
.wrap {{ max-width:1500px; margin:0 auto; padding:32px clamp(14px,3vw,40px) 64px; display:grid; gap:24px; }}
h1,h3 {{ margin:0; }}
h1 {{ font-size:clamp(1.5rem,3vw,2.1rem); }}
.eyebrow {{ font-family:var(--mono); font-size:.78rem; letter-spacing:.06em; color:var(--soft); }}
.lede {{ color:var(--soft); max-width:78ch; margin:6px 0 0; }}
.hero {{ display:flex; flex-wrap:wrap; gap:12px 32px; align-items:end; }}
.big {{ font-size:clamp(2rem,5vw,3.2rem); font-weight:700; font-variant-numeric:tabular-nums; line-height:1.1; }}
.big.up {{ color:var(--up); }} .big.down {{ color:var(--down); }}
.sub {{ color:var(--soft); font-size:.92rem; }}
.filters {{ position:sticky; top:0; z-index:2; background:var(--paper); display:flex; flex-wrap:wrap; gap:8px;
  align-items:center; padding-block:10px; border-bottom:1px solid var(--rule); }}
.filters button {{ font:inherit; font-size:.9rem; border:1px solid var(--rule); background:var(--sheet); color:var(--ink);
  padding:4px 14px; border-radius:999px; cursor:pointer; }}
.filters button[aria-pressed="true"] {{ background:var(--accent); border-color:var(--accent); color:var(--sheet); }}
.filters .count {{ margin-left:auto; font-family:var(--mono); font-size:.85rem; color:var(--soft); }}
.cards {{ display:grid; gap:20px; }}
.card {{ background:var(--sheet); border:1px solid var(--rule); border-radius:8px; padding:16px; display:grid; gap:12px; }}
.card header {{ display:flex; flex-wrap:wrap; align-items:center; gap:6px 10px; }}
.card h3 {{ font-family:var(--mono); font-weight:500; font-size:1.05rem; margin-right:6px; }}
.chip {{ font-size:.8rem; background:var(--chip); padding:2px 10px; border-radius:4px; font-variant-numeric:tabular-nums; }}
.chip.up {{ background:var(--up-bg); color:var(--up); }} .chip.down {{ background:var(--down-bg); color:var(--down); }}
.strip {{ display:grid; grid-template-columns:repeat(4,minmax(220px,1fr)); gap:8px; overflow-x:auto; }}
figure {{ margin:0; display:grid; gap:4px; align-content:start; }}
figure img {{ width:100%; display:block; border:1px solid var(--rule); border-radius:3px; cursor:zoom-in; image-rendering:auto; }}
figcaption {{ font-size:.8rem; color:var(--soft); }}
.pals {{ display:flex; flex-wrap:wrap; gap:6px 28px; font-size:.8rem; color:var(--soft); }}
.pals > div {{ display:flex; align-items:center; gap:3px; flex-wrap:wrap; }}
.pl {{ margin-right:6px; }}
.sw {{ width:18px; height:18px; border-radius:3px; border:1px solid var(--rule); display:inline-block; }}
details summary {{ cursor:pointer; font-size:.9rem; color:var(--soft); }}
.tablewrap {{ overflow-x:auto; margin-top:8px; }}
table.ocr {{ border-collapse:collapse; font-size:.88rem; min-width:560px; width:100%; }}
.ocr th, .ocr td {{ border-bottom:1px solid var(--rule); padding:5px 10px; text-align:left; vertical-align:top; }}
.ocr th {{ color:var(--soft); font-weight:600; font-size:.8rem; }}
.ocr td.num {{ font-family:var(--mono); white-space:nowrap; }}
.ocr tr.diff td {{ background:var(--chip); }}
.ocr .up {{ color:var(--up); font-weight:600; }} .ocr .down {{ color:var(--down); font-weight:600; }}
.zoom {{ position:fixed; inset:0; background:rgb(0 0 0 / .9); z-index:10; display:grid; grid-template-rows:auto 1fr; }}
.zoom .bar {{ display:flex; flex-wrap:wrap; gap:8px; padding:10px 14px; align-items:center; color:#ddd; font-size:.9rem; }}
.zoom .bar button {{ font:inherit; border:1px solid #555; background:#222; color:#eee; padding:4px 12px; border-radius:4px; cursor:pointer; }}
.zoom .bar button[aria-pressed="true"] {{ background:#eee; color:#111; }}
.zoom .bar .hint {{ margin-left:auto; color:#999; font-size:.8rem; }}
.zoom .view {{ overflow:auto; display:grid; place-items:center; padding:8px; }}
.zoom .view img {{ max-width:100%; max-height:calc(100vh - 70px); image-rendering:pixelated; }}
.zoom .view img.full {{ max-width:none; max-height:none; cursor:zoom-out; }}
</style>

<div class="wrap">
  <header>
    <div class="eyebrow">RetroQuant lab · 2026-12-16 · text-protect-vq · K={k} · γ={g}</div>
    <h1>文字保護對色票的效果</h1>
    <p class="lede">同一張圖、同樣 {k} 色，比較「一般 K-Means」和「加文字權重 W = (1 + γT) / 平均」。
    可讀性 = PP-OCRv5 在壓縮後的圖上，還能讀對原圖幾成的字。點圖可以放大，並用 ← → 或 1～4 在四張之間切換比較。</p>
  </header>
  <section class="hero">
    <div>{headline}</div>
    <div class="sub">{ink}{n} 張照片</div>
  </section>

  <nav class="filters" aria-label="篩選">
    <button type="button" data-f="all" aria-pressed="true">全部（{n}）</button>{buttons}
    <span class="count" id="count">{n} 張</span>
  </nav>
  <section class="cards" id="cards">{cards}</section>
</div>

<script>
(() => {{
  const buttons = document.querySelectorAll(".filters button");
  const cards = document.querySelectorAll(".card");
  const count = document.getElementById("count");
  buttons.forEach(b => b.addEventListener("click", () => {{
    buttons.forEach(x => x.setAttribute("aria-pressed", String(x === b)));
    let n = 0;
    cards.forEach(c => {{ const show = b.dataset.f === "all" || c.dataset.flag === b.dataset.f; c.hidden = !show; if (show) n++; }});
    count.textContent = n + " 張";
  }}));

  const names = ["原圖", "文字權重 T", "一般 K-Means", "加文字權重"];
  let zoom = null, imgs = [], cur = 0;
  function show(i) {{
    cur = (i + imgs.length) % imgs.length;
    zoom.querySelector(".view img").src = imgs[cur].src;
    zoom.querySelectorAll(".bar button").forEach((b, j) => b.setAttribute("aria-pressed", String(j === cur)));
  }}
  function close() {{ if (zoom) {{ zoom.remove(); zoom = null; }} }}
  document.getElementById("cards").addEventListener("click", e => {{
    const img = e.target.closest("figure img");
    if (!img) return;
    imgs = [...img.closest(".strip").querySelectorAll("img")];
    zoom = document.createElement("div");
    zoom.className = "zoom";
    zoom.innerHTML = `<div class="bar">${{names.map((n, i) => `<button type="button">${{i + 1}} ${{n}}</button>`).join("")}}
      <span class="hint">← → 或 1～4 切換 · 點圖看原始大小 · Esc 關閉</span><button type="button" class="x">關閉</button></div>
      <div class="view"><img alt=""></div>`;
    zoom.querySelectorAll(".bar button:not(.x)").forEach((b, i) => b.addEventListener("click", () => show(i)));
    zoom.querySelector(".x").addEventListener("click", close);
    zoom.querySelector(".view img").addEventListener("click", ev => ev.target.classList.toggle("full"));
    zoom.querySelector(".view").addEventListener("click", ev => {{ if (ev.target.classList.contains("view")) close(); }});
    document.body.appendChild(zoom);
    show(Number(img.dataset.i));
  }});
  document.addEventListener("keydown", e => {{
    if (!zoom) return;
    if (e.key === "Escape") close();
    else if (e.key === "ArrowRight") show(cur + 1);
    else if (e.key === "ArrowLeft") show(cur - 1);
    else if (e.key >= "1" && e.key <= "4") show(Number(e.key) - 1);
  }});
}})();
</script>
</html>
"""


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("用法：python gallery.py outputs/k4_g64")
    run_dir = Path(sys.argv[1])
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    print(f"寫入 {write_gallery(summary, run_dir)}")
