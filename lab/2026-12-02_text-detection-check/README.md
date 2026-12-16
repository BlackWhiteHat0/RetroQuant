# 2026-12-02 文字偵測：模型比較

| 項目 | 內容 |
|---|---|
| 狀態 | 完成（2026-12-16）；Windows、Linux 各跑一次，結論一致；自己的課堂照片待補 |
| 結論 | **採用 PP-OCRv5 mobile**：合成圖 F1 0.98、每張約 0.12 秒，真實照片也幾乎不漏字；EasyOCR 準度接近但慢 10 倍，docTR 中文漏字 |
| 結果網頁 | 本機：`outputs/gallery.html` |

---

## 1. 目的

提案文件的主要族群是拍板書、投影片、海報的大學生，壓縮後最怕「字糊掉」。所以要另外做一張**文字權重圖 T**，告訴色票演算法哪裡有字：

```
影像 ─► 主體偵測 ─► S ┐
     ─► 線條偵測 ─► E ├─► W = 1 + αS + βE + γT ─► 加權 VQ（色票）
     ─► 文字偵測 ─► T ┘
```

文字偵測**不依賴主體偵測**：DeepLabV3 認不得黑板、投影片、海報（不是 VOC 類別），而且招牌上的字常常在背景裡。三張圖各自算好，最後在 W 合併。

這次只比較「哪個模型找文字找得準、找得快」，**還沒有接到 W、也還沒有做量化**。

## 2. 方法

### 2.1 比較的方法

| 方法 | 說明 | 備註 |
|---|---|---|
| PP-OCRv6 small | PaddleOCR 官方最新一代偵測器（2026-06 發表）；論文稱 tiny 版在 CPU 上比 v5 mobile 快約 3.9 倍、準確度相近 | 另一個虛擬環境（§6）。也有 tiny（更快）、medium（更準） |
| PP-OCRv5 mobile | 上一代的輕量版，支援簡繁中文、英文、日文、手寫 | 同上 |
| EasyOCR（CRAFT） | 學習式文字偵測，以「字元」為單位再連成文字行，對彎曲、傾斜的字也有效 | 只用偵測、不做辨識；和語言無關 |
| docTR（FAST） | Mindee 的文件 OCR，PyTorch 寫的 | 以**單字**為單位框；主要用英文文件訓練，中文可能較弱 |
| RapidOCR（PP-OCR DB） | PaddleOCR 舊版偵測器轉成 ONNX | 選用，和 PP-OCRv5/v6 重複，可以不裝 |
| 傳統方法（形態學） | 形態學梯度 → Otsu 二值化 → 水平閉運算連成一行 → 依大小、長寬比、填滿率篩選 | 不用 AI，當對照組（地位類似上次的 Sobel） |

### 2.2 處理規則

| 規則 | 設定 |
|---|---|
| 圖片尺寸 | 長邊縮到 1280 px（文字比主體更需要解析度，比上次的 768 大） |
| 文字遮罩 | 每個偵測框塗滿 = 1，其他 = 0 |
| 計時 | 每個方法先用一張小圖暖身，計時不含模型載入 |

### 2.3 測試圖片

| 來源 | 張數 | 用途 |
|---|---|---|
| 合成圖 `syn_*` | 6 | 黑板、投影片、白板、海報、講義、招牌。**有標準答案**（每行文字的外框），可以算召回率和精確率 |
| Wikimedia Commons | 最多 28 | 依關鍵字搜尋：黑板、白板、投影片、海報、台北招牌、手寫筆記、菜單。作者與授權記錄在 `images/SOURCES.json` |
| 自己的照片 `images/my/` | 不限 | **最重要**：真的課堂照片。放進去就會一起處理 |

合成圖的中文字型會依序找 Windows 的微軟正黑體、macOS 的蘋方、Linux 的 Noto Sans CJK；都找不到時只畫英文。
Commons 是關鍵字搜尋，結果可能隨時間改變，不適合的圖直接從 `images/` 刪掉即可。

### 2.4 分數（只有合成圖）

| 指標 | 定義 |
|---|---|
| 召回率 | 標準答案的文字像素，有幾成被偵測區域蓋到。**最重要**：漏掉的字就不會被保護 |
| 精確率 | 偵測區域有幾成落在標準答案內（標準答案先外擴 6 px，容許框比字大一點） |
| F1 | 兩者的調和平均 |

合成圖比真實照片乾淨很多，分數只能拿來**比較方法之間的高低**，不代表真實照片的表現。

## 3. 結果

環境：Windows、Python 3.12、只用 CPU。主環境 torch 2.15.0+cpu；Paddle 環境 paddlepaddle 3.2.2。

### 3.1 合成圖（6 張，有標準答案）— Windows

| 方法 | 每張時間 | 召回率 | 精確率 | F1 |
|---|---|---|---|---|
| **PP-OCRv6 small** | **0.13 s** | **0.99** | **0.97** | **0.98** |
| **PP-OCRv5 mobile** | **0.12 s** | **0.99** | **0.97** | **0.98** |
| EasyOCR（CRAFT） | 1.21 s | 0.99 | 0.91 | 0.95 |
| docTR（FAST） | 0.33 s | 0.65 | 1.00 | 0.74 |
| 傳統方法（形態學） | 0.00 s | 0.60 | 1.00 | 0.71 |

### 3.1b 合成圖 — Linux 重現（2026-12-16）

環境：Ubuntu 26.04、Python 3.12.14、只用 CPU（24 執行緒）。主環境 torch 2.15.0+cpu、easyocr 1.7.2、python-doctr 1.2.0、opencv-python-headless 5.1.0；Paddle 環境 paddlepaddle 3.2.2、paddleocr 3.8.0。用 `reproduce_linux.sh` 的步驟跑（§6.2）。

| 方法 | 每張時間 | 召回率 | 精確率 | F1 |
|---|---|---|---|---|
| **PP-OCRv6 small** | **0.07 s** | **0.99** | **0.97** | **0.98** |
| **PP-OCRv5 mobile** | **0.04 s** | **0.99** | **0.98** | **0.98** |
| EasyOCR（CRAFT） | 1.76 s | 0.98 | 0.92 | 0.95 |
| docTR（FAST） | 0.40 s | 0.61 | 1.00 | 0.71 |
| 傳統方法（形態學） | 0.00 s | 0.64 | 1.00 | 0.75 |

和 Windows 比較：

- **排名和結論完全一樣**：PP-OCR 最好，EasyOCR 準度接近但慢很多，docTR 和傳統方法漏字。
- F1 差距都在 0.04 以內。合成圖用的字型不同（Windows 是微軟正黑體，Linux 是 Noto Sans CJK），所以圖片本身就不完全相同，小差距是正常的。
- 時間只能在同一台機器內比較。這台機器上 PP-OCR 比 EasyOCR 快 25～40 倍（Windows 上約 10 倍）。
- RapidOCR 沒有裝（選用），所以被跳過。

### 3.2 觀察

1. **PP-OCR 和 EasyOCR 幾乎沒有漏字**（召回 0.99）。對「保護文字」來說召回率最重要，漏掉的字就不會被保護。
2. **PP-OCR 的框比較貼字**（精確 0.97 vs EasyOCR 0.91），而且**快將近 10 倍**。EasyOCR 每張 1.2 秒，比主體偵測（DeepLabV3 約 0.11 秒）慢很多，放進壓縮流程會是瓶頸。
3. **PP-OCRv5 和 v6 在合成圖上分不出差別**，要看真實照片。
4. **docTR 漏掉約三分之一**，推測是中文認得差（主要用英文文件訓練），而且以單字為單位框。
5. 傳統方法漏掉海報大標題、彩色招牌上的字、低對比的字，證明用 AI 有明顯差異。
6. 合成圖比真實照片乾淨很多，分數只能比較方法之間的高低，**還需要看真實照片**。

### 3.3 真實照片（Wikimedia，人工檢查）

| 照片 | PP-OCRv6 | PP-OCRv5 | EasyOCR | docTR | 傳統方法 |
|---|---|---|---|---|---|
| `board_01` 黑板公式 | 文字 31.5%、4 框 | 34.0%、4 框 | 18.0%、11 框 | 14.1%、18 框 | 0.4%、5 框 |
| `menu_01` 中文菜單（小字、密集） | 19.1%、59 框 | 17.9%、110 框 | 17.7%、53 框 | 8.0%、109 框 | 0.4%、7 框 |

1. **PP-OCR 和 EasyOCR 在真實照片上也幾乎不漏字**，和合成圖一致。
2. **docTR 在中文菜單上明顯漏字**（文字佔比只有其他 AI 的一半），中文是主要情境，淘汰。
3. **傳統方法在真實照片上幾乎完全失敗**，只適合當對照組。
4. **PP-OCR 的框偏大**：黑板那張把整行公式框成一個大框，字與字之間的空白黑板也包進去，文字佔比達 1/3。
   如果 T 直接用「框塗滿」，色票會把顏色浪費在空白處，所以正式模組要在框內再依筆畫加權（見 §4）。
5. **v5 和 v6 準度、速度都差不多**，差在切框粒度：v6 較常把相鄰欄位合成大框（菜單 59 框），v5 一格一框（110 框）。

### 3.4 環境問題

- **paddlepaddle 3.3.0 在 CPU 上會出錯**（`NotImplementedError: ConvertPirAttribute2RuntimeAttribute not support ...`，oneDNN 的已知問題）。降到 3.2.x 就正常，所以安裝指令要寫 `"paddlepaddle<3.3"`。
- PaddlePaddle 和 torch 分開兩個虛擬環境。如果正式採用 PP-OCR，要討論主環境怎麼處理（例如改用 ONNX 版本，或把 torch 的部分也換掉）。

Linux 上另外遇到的問題：

- **一定要用 Python 3.12**。Ubuntu 26.04 的系統 Python 是 3.14，PaddlePaddle 3.2.x 沒有對應版本，要另外裝 3.12（§6.2）。
- **easyocr 會順便裝 `opencv-python`**，和專案規定的 headless 版衝突，裝完要照 `requirements.txt` 的註解換回 headless（腳本會自動處理）。
- **paddleocr 會裝非 headless 的 `opencv-contrib-python`**，需要系統的 `libGL.so.1`。桌面版 Ubuntu 通常已經有，伺服器版要 `sudo apt install libgl1 libglib2.0-0t64`。
- **PP-OCR 第一次下載模型很慢**：這次 v6、v5 各花了約 12 分鐘（模型只有幾 MB，慢在連線）。下載完會存在 `~/.paddlex/official_models/`，之後就不用再等。
- **Wikimedia Commons 的搜尋結果不穩定**：同一個關鍵字，不同時間搜尋到的張數不同。這次 board、whiteboard、slide 三組都是 0 張，只下載到 poster、sign、notes、menu 共 16 張。這只影響「目視檢查」用的照片，不影響合成圖的分數。可以重跑 `fetch_images.py` 補抓（已經下載的會跳過）。
- 下載到的 poster_01～04 幾乎沒有字，四個 AI 方法都偵測不到東西，之後可以換掉。

## 4. 結論

**採用 PP-OCRv5 mobile 當文字偵測器。** Linux 重現的分數和排名相同（§3.1b），在那台機器上 PP-OCR 比 EasyOCR 快 25～40 倍。

| 理由 | 說明 |
|---|---|
| 準度 | 合成圖召回 0.99、F1 0.98，真實照片（黑板、中文菜單）也幾乎不漏字 |
| 速度 | 每張約 0.12 秒（CPU），和主體偵測同一個量級；EasyOCR 慢 10 倍，會變成瓶頸 |
| 框的粒度 | 比 v6 切得細，做權重圖時比較不會浪費顏色在空白處 |
| 穩定性 | v5 已推出一年多；v6 很新，之後 paddleocr 改版時比較可能出相容問題 |

v6 在合成圖上分數相同，正式模組會把模型名稱做成可切換的設定，之後想換只要改一個參數。

正式模組要處理的事：

- **框內依筆畫加權**：框內有筆畫的地方權重高、空白處低，解決框偏大的問題
- **環境整合**：PaddlePaddle 能不能和 torch 放同一個環境；不行就改用 PP-OCRv5 的 ONNX 版（只需要 onnxruntime）
- **出錯保護**：OCR 失敗時回傳全 0 的 T，壓縮流程照常進行

這是實驗層級的結論；要正式採用，請在組會確認後寫進 `docs/DECISIONS.md`。

## 5. 下一步

- [x] 在 Windows 上跑 PP-OCRv5/v6、EasyOCR、docTR，填 §3
- [x] 在網頁上檢查 Commons 的結果，決定 v5 還是 v6 → **v5 mobile**
- [x] 在 Linux（Ubuntu）上重現，補 §3.1b 與 `reproduce_linux.sh`
- [ ] 決定 PaddlePaddle 怎麼放進主環境（同一環境、ONNX 版、或分開）
- [ ] 每人放 5～10 張自己的課堂照片（板書、投影片、海報）進 `images/my/` 一起比較
- [ ] 正式模組：T 採「框內依筆畫加權」，再決定要不要外擴、模糊
- [ ] 和做色票的隊友確認 γ 怎麼加進 W，以及 T 的格式：(H, W) float32、範圍 0～1
- [ ] 提供「文字面積比例」給做分類的隊友，當判斷筆記類照片的特徵

## 6. 重現方式

PaddlePaddle 和 torch 放在同一個環境容易衝突，所以分兩個虛擬環境跑，**結果會自動合併**到同一份 `outputs/summary.json`。
兩個環境要依序跑（先主環境、再 Paddle），不要同時跑，否則會互相蓋掉 `summary.json`。

### 6.1 Windows（PowerShell）

**步驟 1：主環境（.venv）跑 EasyOCR、docTR、傳統方法**

```powershell
cd C:\Users\user\Documents\RetroQuant
.venv\Scripts\Activate.ps1
pip install -r lab/2026-12-02_text-detection-check/requirements.txt

cd lab/2026-12-02_text-detection-check
python fetch_images.py      # 產生合成圖 + 下載 Commons 圖片（沒網路時加 --no-commons）
python run.py
deactivate
```

**步驟 2：Paddle 環境（.venv-paddle）跑 PP-OCRv5、v6**

```powershell
cd C:\Users\user\Documents\RetroQuant
py -3.12 -m venv .venv-paddle
.venv-paddle\Scripts\Activate.ps1
pip install "paddlepaddle<3.3" paddleocr   # 3.3.0 在 CPU 上有 bug，見 §3.4

cd lab/2026-12-02_text-detection-check
python run.py --only ppocrv6 --only ppocrv5
```

`.venv-paddle` 已經被 `.gitignore` 的 `.venv-*/` 排除，不會進 git。第一次執行會自動下載模型。
如果裝的 paddleocr 版本還沒有 PP-OCRv6，`ppocrv6` 會被自動跳過，只跑 v5。

**步驟 3：做成網頁（哪個環境都可以）**

```powershell
python make_gallery.py
start outputs/gallery.html
```

**選用：RapidOCR**（裝在主環境，用 `--no-deps` 避免裝到 opencv-python）

```powershell
pip install --no-deps rapidocr_onnxruntime
pip install onnxruntime pyclipper shapely pyyaml six tqdm
```

### 6.2 Linux（Ubuntu）

**事前準備（只要做一次）**

| 需要 | 檢查方式 | 安裝方式 |
|---|---|---|
| Python 3.12 | `python3.12 --version` | Ubuntu 24.04：`sudo apt install python3.12 python3.12-venv`。Ubuntu 26.04 的系統 Python 是 3.14，要另外裝 3.12（例如 `uv python install 3.12`，或自行編譯），再用 `PYTHON=` 指定路徑 |
| 中文字型（畫合成圖） | `fc-list :lang=zh` 有輸出 | `sudo apt install fonts-noto-cjk` |
| libGL（Paddle 環境的 opencv） | `ldconfig -p \| grep libGL.so.1` 有輸出 | `sudo apt install libgl1 libglib2.0-0t64`（24.04 以前是 `libglib2.0-0`） |

沒有中文字型時，合成圖只會畫英文，分數會和 §3 不同。

**方法 A：一鍵重現**

```bash
cd ~/RetroQuant                                         # repo 根目錄
bash lab/2026-12-02_text-detection-check/reproduce_linux.sh
# 選項：--no-commons（不下載 Commons 圖片）、--skip-install（環境已裝好，只重跑）
# 指定 Python：PYTHON=~/.local/python3.12/bin/python3.12 bash lab/.../reproduce_linux.sh
```

腳本會依序做完方法 B 的所有步驟，最後告訴你網頁在哪裡。系統套件只會提醒，不會自動 `sudo`。

**方法 B：一步一步跑**

步驟 1：主環境（.venv）跑 EasyOCR、docTR、傳統方法

```bash
cd ~/RetroQuant
python3.12 -m venv .venv
.venv/bin/pip install -r Requirement/requirements_torch_cpu.txt
.venv/bin/pip install -r lab/2026-12-02_text-detection-check/requirements.txt
# easyocr 會順便裝 opencv-python，換回專案規定的 headless 版
.venv/bin/pip uninstall -y opencv-python
.venv/bin/pip install --force-reinstall --no-deps opencv-python-headless

cd lab/2026-12-02_text-detection-check
../../.venv/bin/python fetch_images.py      # 沒網路時加 --no-commons
../../.venv/bin/python run.py --fresh
```

步驟 2：Paddle 環境（.venv-paddle）跑 PP-OCRv5、v6

```bash
cd ~/RetroQuant
python3.12 -m venv .venv-paddle
.venv-paddle/bin/pip install "paddlepaddle<3.3" paddleocr   # 3.3.0 在 CPU 上有 bug，見 §3.4

cd lab/2026-12-02_text-detection-check
../../.venv-paddle/bin/python run.py --only ppocrv6 --only ppocrv5
```

第一次執行會下載模型，可能要 10 分鐘以上（§3.4），畫面停在 `Fetching ... files` 是正常的。

步驟 3：做成網頁

```bash
../../.venv/bin/python make_gallery.py
xdg-open outputs/gallery.html
```

選用的 RapidOCR 安裝方式和 Windows 一樣，把 `pip` 換成 `../../.venv/bin/pip`。

### 6.3 其他

其他用法：`python run.py --only easyocr`（只跑某個方法）、`python run.py --fresh`（不合併舊結果，重新開始）。
沒安裝的方法會自動跳過，原因寫在 `outputs/summary.json` 的 `skipped`，網頁上也會列出來。

| 檔案 | 內容 |
|---|---|
| `reproduce_linux.sh` | Linux 一鍵重現（§6.2 方法 A） |
| `fetch_images.py` | 產生合成圖與標準答案、從 Commons 搜尋下載圖片、記錄來源與授權 |
| `run.py` | 跑各個方法，輸出疊圖、`summary.json`，有標準答案時算分數 |
| `preview_text_map.py` | 預覽正式模組 `src/retroquant/core/text.py` 的 T：原圖＋框／框塗滿／框內依筆畫加權，三格並排（要在 `.venv-paddle` 跑） |
| `make_gallery.py` | 整理成單檔網頁，圖片內嵌。**會包含 `images/my/` 的照片，分享前注意** |
| `outputs/<圖名>/` | `original`、`gt`（合成圖才有）、每個方法一張疊圖 |
