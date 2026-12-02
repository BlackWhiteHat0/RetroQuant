"""把 outputs/ 的結果整理成單檔網頁 outputs/gallery.html（圖片內嵌，可以直接分享）。

用法：python make_gallery.py   （先跑 run.py）
注意：gallery.html 會內嵌 images/my/ 的照片，分享前想清楚。
"""

import base64
import html
import json
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
PANEL_WIDTH = 560

SET_LABEL = {"synthetic": "合成（有標準答案）", "commons": "Wikimedia", "mine": "我的照片"}

# 看過結果後，把人工觀察寫在這裡：名稱 -> ("ok" | "warn" | "info", 說明)
NOTES: dict[str, tuple[str, str]] = {}


def b64(path: Path) -> str:
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    img = cv2.resize(img, (PANEL_WIDTH, round(h * PANEL_WIDTH / w)), interpolation=cv2.INTER_AREA)
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def fmt_pct(x) -> str:
    return "—" if x is None else f"{x:.0%}"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def credit(src: dict) -> str:
    s = src.get("set")
    if s == "synthetic":
        return f"合成圖：{html.escape(src.get('desc', ''))}（字型 {html.escape(src.get('font', ''))}）"
    if s == "commons":
        return (f'{html.escape(src.get("artist", "?")[:60])} · {html.escape(src.get("license", "?"))} · '
                f'<a href="{html.escape(src.get("page", "#"))}">Wikimedia Commons</a> · 搜尋「{html.escape(src.get("query", ""))}」')
    return "自己的照片（images/my/）"


def card(row: dict, methods: list[dict]) -> str:
    name = row["name"]
    d = OUT / name
    panels = [("original", "原圖")]
    if (d / "gt.jpg").exists():
        panels.append(("gt", "標準答案"))
    panels += [(m["name"], m["label"]) for m in methods]

    figs = []
    for key, label in panels:
        cap = label
        if key in row["methods"]:
            r = row["methods"][key]
            cap += f" · 文字 {r['text_ratio']:.1%} · {r['boxes']} 框"
            if "f1" in r:
                cap += f" · F1 {r['f1']:.2f}"
            if r.get("error"):
                cap += " · ⚠ 出錯"
        figs.append(f'<figure><img src="{b64(d / (key + ".jpg"))}" alt="{name} {html.escape(label)}" loading="lazy">'
                    f'<figcaption>{html.escape(cap)}</figcaption></figure>')

    note = NOTES.get(name)
    note_html = f'<p class="note note-{note[0]}">{html.escape(note[1])}</p>' if note else ""
    flags = [row["source"].get("set", "mine")] + (["warn"] if note and note[0] == "warn" else [])
    times = " · ".join(f"{m['name']} {row['methods'][m['name']]['sec']:.2f}s" for m in methods)
    gt = f'<span class="ratio">標準答案文字 {row["gt_ratio"]:.1%}</span>' if "gt_ratio" in row else ""
    return f"""
<article class="card" data-flags="{' '.join(flags)}">
  <header class="card-head"><h3>{html.escape(name)}</h3>
    <span class="tag">{SET_LABEL.get(row['source'].get('set'), '')}</span>{gt}</header>
  {note_html}
  <div class="strip" style="--n:{len(panels)}">{''.join(figs)}</div>
  <p class="credit">{credit(row['source'])} · {row['size'][0]}×{row['size'][1]} · {times}</p>
</article>"""


def method_table(rows: list[dict], methods: list[dict]) -> str:
    body = []
    for m in methods:
        rs = [r["methods"][m["name"]] for r in rows]
        syn = [x for x in rs if "f1" in x]
        errs = sum(1 for x in rs if x.get("error"))
        f1 = mean([x["f1"] for x in syn])
        f1_txt = "—" if f1 is None else f"{f1:.2f}"
        body.append(
            f"<tr><th>{html.escape(m['label'])}</th>"
            f"<td>{mean([x['sec'] for x in rs]):.2f}s</td>"
            f"<td>{fmt_pct(mean([x.get('recall') for x in syn]))}</td>"
            f"<td>{fmt_pct(mean([x.get('precision') for x in syn]))}</td>"
            f"<td>{f1_txt}</td>"
            f"<td>{errs or ''}</td></tr>"
        )
    return "".join(body)


def main() -> None:
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    rows, methods = summary["images"], summary["methods"]
    counts = {k: sum(1 for r in rows if r["source"].get("set") == k) for k in SET_LABEL}
    n_syn = counts["synthetic"]
    skipped = "".join(f"<li><b>{html.escape(k)}</b>：{html.escape(v[:200])}</li>" for k, v in summary["skipped"].items())
    skipped_html = f'<section class="panel"><h2>沒有跑的方法</h2><ul class="finds">{skipped}</ul></section>' if skipped else ""
    buttons = "".join(
        f'<button type="button" data-filter="{k}" aria-pressed="false">{v}（{counts[k]}）</button>'
        for k, v in SET_LABEL.items() if counts[k]
    )
    page = TEMPLATE.format(
        n=len(rows), n_syn=n_syn, n_methods=len(methods), max_side=summary["max_side"],
        table=method_table(rows, methods), skipped=skipped_html, buttons=buttons,
        cards="".join(card(r, methods) for r in rows),
    )
    (OUT / "gallery.html").write_text(page, encoding="utf-8")
    print(f"寫入 {OUT / 'gallery.html'}（{len(page) / 1e6:.1f} MB）")


TEMPLATE = """<!DOCTYPE html>
<html lang="zh-Hant">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>文字偵測比較</title>
<style>
:root {{
  --paper: #f6f7f8; --sheet: #fff; --ink: #1d2328; --ink-soft: #5a6670; --rule: #dde2e6;
  --accent: #0f6e78; --warn: #a8550c; --warn-bg: #fdf1e4; --ok: #2f7d4f; --ok-bg: #e9f4ed; --info-bg: #eef3f5;
  --font-body: "Noto Sans TC", "Microsoft JhengHei", "PingFang TC", system-ui, sans-serif;
  --font-mono: ui-monospace, "Cascadia Mono", Consolas, Menlo, monospace;
}}
@media (prefers-color-scheme: dark) {{
  :root {{ color-scheme: dark; --paper: #14181b; --sheet: #1c2226; --ink: #e4e9ec; --ink-soft: #9aa7b0; --rule: #2e373d;
    --accent: #5cc3cc; --warn: #f0a560; --warn-bg: #33261a; --ok: #7cc79a; --ok-bg: #1b2c22; --info-bg: #1f2a30; }}
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--paper); color: var(--ink); font-family: var(--font-body); line-height: 1.6; }}
.wrap {{ max-width: 1440px; margin: 0 auto; padding: 32px clamp(16px, 3vw, 40px) 64px; display: grid; gap: 28px; }}
a {{ color: var(--accent); }}
h1, h2, h3 {{ margin: 0; }}
h1 {{ font-size: clamp(1.6rem, 3vw, 2.2rem); }}
h2 {{ font-size: 1.15rem; }}
.eyebrow {{ font-family: var(--font-mono); font-size: .78rem; letter-spacing: .06em; color: var(--ink-soft); text-transform: uppercase; }}
.lede {{ max-width: 72ch; color: var(--ink-soft); margin: 8px 0 0; }}
.panel {{ display: grid; gap: 10px; }}
table {{ border-collapse: collapse; background: var(--sheet); border: 1px solid var(--rule); font-variant-numeric: tabular-nums; }}
th, td {{ padding: 8px 14px; border-bottom: 1px solid var(--rule); text-align: right; }}
th:first-child, thead th:first-child {{ text-align: left; }}
thead th {{ font-size: .85rem; color: var(--ink-soft); font-weight: 600; }}
.finds {{ margin: 0; padding-left: 1.2em; display: grid; gap: 6px; font-size: .95rem; }}
.filters {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; position: sticky; top: 0; z-index: 2; background: var(--paper); padding-block: 10px; border-bottom: 1px solid var(--rule); }}
.filters button {{ font: inherit; font-size: .9rem; border: 1px solid var(--rule); background: var(--sheet); color: var(--ink); padding: 5px 14px; border-radius: 999px; cursor: pointer; }}
.filters button[aria-pressed="true"] {{ background: var(--accent); border-color: var(--accent); color: var(--sheet); }}
.filters .count {{ margin-left: auto; font-family: var(--font-mono); font-size: .85rem; color: var(--ink-soft); }}
.cards {{ display: grid; gap: 20px; }}
.card {{ background: var(--sheet); border: 1px solid var(--rule); border-radius: 8px; padding: 16px; display: grid; gap: 12px; }}
.card-head {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px 12px; }}
.card-head h3 {{ font-family: var(--font-mono); font-size: 1.05rem; font-weight: 500; }}
.tag {{ font-size: .78rem; background: var(--info-bg); padding: 1px 8px; border-radius: 4px; }}
.ratio {{ font-family: var(--font-mono); font-size: .85rem; color: var(--ink-soft); }}
.note {{ margin: 0; font-size: .92rem; padding: 8px 12px; border-radius: 4px; }}
.note-warn {{ background: var(--warn-bg); color: var(--warn); }}
.note-ok {{ background: var(--ok-bg); color: var(--ok); }}
.note-info {{ background: var(--info-bg); }}
.strip {{ display: grid; grid-template-columns: repeat(var(--n), minmax(200px, 1fr)); gap: 8px; overflow-x: auto; padding-bottom: 4px; }}
figure {{ margin: 0; display: grid; gap: 4px; align-content: start; }}
figure img {{ width: 100%; display: block; border: 1px solid var(--rule); border-radius: 3px; cursor: zoom-in; }}
figcaption {{ font-size: .8rem; color: var(--ink-soft); }}
.credit {{ margin: 0; font-size: .78rem; color: var(--ink-soft); font-family: var(--font-mono); overflow-wrap: anywhere; }}
.zoom {{ position: fixed; inset: 0; background: rgb(0 0 0 / .85); display: grid; place-items: center; padding: 24px; z-index: 10; cursor: zoom-out; }}
.zoom img {{ max-width: 100%; max-height: 100%; }}
</style>

<div class="wrap">
  <header>
    <div class="eyebrow">RetroQuant lab · 2026-12-02 · text-detection-check</div>
    <h1>文字偵測比較</h1>
    <p class="lede">找出照片中「文字在哪裡」，之後當作文字權重 T 併進 W = 1 + αS + βE + γT。紅色＝偵測到的文字區域，黃框＝偵測框。
    共 {n} 張、{n_methods} 種方法，長邊縮到 {max_side} px，只用 CPU。</p>
  </header>

  <section class="panel">
    <h2>各方法平均</h2>
    <p class="lede" style="margin:0">召回率／精確率／F1 只用 {n_syn} 張合成圖計算（只有它們有標準答案）。召回率＝文字被蓋到幾成；精確率＝偵測區域有幾成真的是文字。</p>
    <div style="overflow-x:auto"><table>
      <thead><tr><th>方法</th><th>每張時間</th><th>召回率</th><th>精確率</th><th>F1</th><th>出錯張數</th></tr></thead>
      <tbody>{table}</tbody>
    </table></div>
  </section>
  {skipped}

  <nav class="filters" aria-label="篩選">
    <button type="button" data-filter="all" aria-pressed="true">全部（{n}）</button>{buttons}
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
    const f = b.dataset.filter;
    buttons.forEach(x => x.setAttribute("aria-pressed", String(x === b)));
    let n = 0;
    cards.forEach(c => {{
      const show = f === "all" || c.dataset.flags.split(" ").includes(f);
      c.hidden = !show; if (show) n++;
    }});
    count.textContent = n + " 張";
  }}));
  document.getElementById("cards").addEventListener("click", e => {{
    if (e.target.tagName !== "IMG") return;
    const z = document.createElement("div");
    z.className = "zoom";
    z.innerHTML = `<img src="${{e.target.src}}" alt="">`;
    z.addEventListener("click", () => z.remove());
    document.body.appendChild(z);
  }});
  document.addEventListener("keydown", e => {{ if (e.key === "Escape") document.querySelectorAll(".zoom").forEach(z => z.remove()); }});
}})();
</script>
</html>
"""

if __name__ == "__main__":
    main()
