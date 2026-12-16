# 下次要做的事：文字保護＋色票

最後更新：2026-12-16（patiencee）

---

## 0. 目前進度

| 項目 | 位置 | 狀態 |
|---|---|---|
| 文字偵測模型比較，選定 PP-OCRv5 mobile | `lab/2026-12-02_text-detection-check/` | ✅ 已合併（PR #1） |
| 文字保護模組：T、文字比例、出錯保護 | `src/retroquant/core/text.py` | ✅ 已合併（PR #2） |
| 色票模組：加權 k-means++、Lloyd、空群重種、分塊 assign | `src/retroquant/core/weighted_vq.py` | ✅ 完成，17 個測試 |
| OCR 可讀性指標 | `src/retroquant/eval/readability.py` | ✅ 完成 |
| 文字保護對色票的效果（K=2～32 × γ 掃描、結果網頁） | `lab/2026-12-16_text-protect-vq/` | ✅ 完成 |

**主要結論**：開文字保護在 K=2～32 都沒有讓 OCR 可讀性變差；K=4（γ=64）74.6% → 79.6%、K=16（γ=32）88.8% → 93.3%。γ=32 是安全預設。樣本只有 6 張、237 字。

---

## 1. 先做：把這批推上去

- [ ] `git status` 確認只有 `src/`、`tests/`、`lab/` 的變更
- [ ] 開分支 `feat/weighted-vq`，commit，push，發 PR 給 BlackWhiteHat0
- [ ] **借用的電腦**：
  - git 名字、email 改成只對這個 repo 有效（`git config user.name ...`），清掉 `--global` 的設定
  - 不再用這台電腦時，到「認證管理員 → Windows 認證」移除 `git:https://github.com`

---

## 2. 色票功能：低色數風格與調色盤控制

對應提案文件第三節「低色數風格與調色盤控制」：Pixel／Retro／Poster 風格，支援 8／16／32 色票鎖定與替換。目前只完成「產生 K 色色票」，大約 3 成。

由簡單到難：

### 2.1 色票替換與匯出（約半天）

- [ ] `replace_color(palette_u8, k, rgb)`：色號不變，只換色票 → `recon = new_palette[labels]`
- [ ] 匯出色票（規格 FR-08）：色塊 PNG ＋ JSON／HEX 色碼
- [ ] 測試：替換後 labels 不變、匯出再讀回一致

### 2.2 色票鎖定（約 1 天）

- [ ] `fit(..., fixed=palette_u8 的子集)`：鎖定的顏色在初始化時先放進去，Lloyd 更新時不移動，其他 K − n 色照常找
- [ ] k-means++ 要從「已鎖定的顏色」開始算 D²
- [ ] 測試：鎖定的顏色一定原樣出現在結果裡；J 仍然單調不增

### 2.3 Pixel 風、Retro 風（約 1 天）

- [ ] Pixel：先縮小（INTER_AREA）→ 量化 → 用最近鄰放大回去（INTER_NEAREST），像素格大小可調
- [ ] Retro：固定經典色盤（例如 Game Boy 4 色綠、PICO-8 16 色），直接 `assign`；也可以用 2.2 的鎖定功能「部分固定」
- [ ] 風格預設和文字保護可以一起開（例如 Pixel 風＋保護字）

### 2.4 抖色與 Poster 風（最複雜）

- [ ] `core/dither.py`：Floyd–Steinberg ＋ 邊緣保護，規格在 SPEC §4.5（內層迴圈建議用 Numba）
- [ ] Poster：先平滑（例如 bilateral 或 mean shift）再量化，做出大色塊

---

## 3. 讓文字保護的結論更可靠

- [ ] **補照片**：拍 10～20 張自己的課堂板書、投影片、講義，放進 `lab/2026-12-02_text-detection-check/images/my/`，目標 1000 字以上
- [ ] 重跑 K × γ 掃描（指令見 §5）
- [ ] 試 `box_floor` 0.3 → 0.1 會不會更好
- [ ] **和 JPEG 比**：在相同檔案大小下比 OCR 可讀性。賣點是贏過「一般壓縮」（LINE、JPEG），不只是贏過一般 K-Means

---

## 4. 要和隊友對的事

- [ ] 色票由我（patiencee）接手，原本的負責人還沒開始做 → 告知
- [ ] 主體 S、邊緣 E（`segmenter.py`、`edge.py`、`fusion.py`）誰做？做完後 W = 1 + αS + βE + γT 才能完整測
- [ ] Streamlit 工作室（C）進度？結果網頁的四格比較、色票色塊可以直接拿去用
- [ ] 文字保護定位為「選用模式」：AI 分類判斷為筆記類照片時才開
- [ ] `.rq` 一般平台打不開 → 另外輸出 PNG-8，才能真的上傳作業

---

## 5. 環境與指令備忘

| 項目 | 說明 |
|---|---|
| Paddle 相關（文字偵測、可讀性、preview） | 用 `.venv-paddle`；裡面也裝了 torch、pytest |
| paddlepaddle 版本 | **一定要 `< 3.3`**（3.3.0 在 CPU 上有 bug），目前 3.2.2 |
| 跑全部測試 | repo 根目錄：`python -m pytest tests -q` → 52 passed, 1 skipped（跳過的是 sklearn 比對） |
| 黃色 `OMP_NUM_THREADS` 警告 | 是之前在視窗裡設了 4；開新視窗就消失，量速度時要開新視窗 |
| EasyOCR 和 Paddle 同環境會變慢 | 1.2 秒 → 8.5 秒；正式只用 PP-OCR 所以先不處理。之後主體偵測（torch）若變慢，先試 `OMP_NUM_THREADS` |

**看效果（會產生結果網頁）**：

```powershell
cd C:\Users\user\Documents\RetroQuant
.venv-paddle\Scripts\Activate.ps1
cd lab\2026-12-16_text-protect-vq
python preview.py --only board --k 4 --gamma 64
start outputs\k4_g64\gallery.html
```

**一次掃多組 K × γ，只印結果**：

```powershell
$env:PYTHONIOENCODING = "utf-8"
[Console]::OutputEncoding = [Text.Encoding]::UTF8
foreach ($k in 4, 8, 16, 32) {
  foreach ($g in 32, 64) {
    $line = python preview.py --only board --k $k --gamma $g 2>$null | Select-String "依字數加權"
    "K=$k  gamma=$g  $line"
  }
}
```

跑的時候畫面會空白好幾分鐘，是正常的。要中斷就一直按 Ctrl+C 直到回到提示字元。
