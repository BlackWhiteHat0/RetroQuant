# 2026-12-02 文字偵測：模型比較

| 項目 | 內容 |
|---|---|
| 狀態 | 合成圖比較完成；真實照片（Commons、自己的照片）待人工檢查 |
| 結論 | 初步：PP-OCR（v5 mobile / v6 small）最好，F1 0.98、每張約 0.12 秒；EasyOCR 準度接近但慢 10 倍 |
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

### 3.1 合成圖（6 張，有標準答案）

| 方法 | 每張時間 | 召回率 | 精確率 | F1 |
|---|---|---|---|---|
| **PP-OCRv6 small** | **0.13 s** | **0.99** | **0.97** | **0.98** |
| **PP-OCRv5 mobile** | **0.12 s** | **0.99** | **0.97** | **0.98** |
| EasyOCR（CRAFT） | 1.21 s | 0.99 | 0.91 | 0.95 |
| docTR（FAST） | 0.33 s | 0.65 | 1.00 | 0.74 |
| 傳統方法（形態學） | 0.00 s | 0.60 | 1.00 | 0.71 |

### 3.2 觀察

1. **PP-OCR 和 EasyOCR 幾乎沒有漏字**（召回 0.99）。對「保護文字」來說召回率最重要，漏掉的字就不會被保護。
2. **PP-OCR 的框比較貼字**（精確 0.97 vs EasyOCR 0.91），而且**快將近 10 倍**。EasyOCR 每張 1.2 秒，比主體偵測（DeepLabV3 約 0.11 秒）慢很多，放進壓縮流程會是瓶頸。
3. **PP-OCRv5 和 v6 在合成圖上分不出差別**，要看真實照片。
4. **docTR 漏掉約三分之一**，推測是中文認得差（主要用英文文件訓練），而且以單字為單位框。
5. 傳統方法漏掉海報大標題、彩色招牌上的字、低對比的字，證明用 AI 有明顯差異。
6. 合成圖比真實照片乾淨很多，分數只能比較方法之間的高低，**還需要看真實照片**。

### 3.3 環境問題

- **paddlepaddle 3.3.0 在 CPU 上會出錯**（`NotImplementedError: ConvertPirAttribute2RuntimeAttribute not support ...`，oneDNN 的已知問題）。降到 3.2.x 就正常，所以安裝指令要寫 `"paddlepaddle<3.3"`。
- PaddlePaddle 和 torch 分開兩個虛擬環境。如果正式採用 PP-OCR，要討論主環境怎麼處理（例如改用 ONNX 版本，或把 torch 的部分也換掉）。

## 4. 結論

在合成圖上，**PP-OCR（v5 mobile 或 v6 small）是最好的選擇**：召回率和 EasyOCR 一樣高、框更準、速度快約 10 倍。v5 和 v6 要再用真實照片分高下。

正式採用前要確認：

- 真實照片（板書、投影片、海報）上的表現是否一樣好
- 環境整合：PaddlePaddle 能不能和專案的 torch 放在同一個環境，或改用 ONNX 版本

## 5. 下一步

- [x] 在 Windows 上跑 PP-OCRv5/v6、EasyOCR、docTR，填 §3
- [ ] 在網頁上檢查 Commons 和自己照片的結果，決定 v5 還是 v6
- [ ] 決定 PaddlePaddle 怎麼放進主環境（同一環境、ONNX 版、或分開）
- [ ] 每人放 5～10 張自己的課堂照片（板書、投影片、海報）進 `images/my/` 一起比較
- [ ] 選定方法後，決定 T 是「框塗滿」還是「框內再依筆畫加權」，以及要不要外擴、模糊
- [ ] 和做色票的隊友確認 γ 怎麼加進 W，以及 T 的格式：(H, W) float32、範圍 0～1
- [ ] 提供「文字面積比例」給做分類的隊友，當判斷筆記類照片的特徵

## 6. 重現方式

PaddlePaddle 和 torch 放在同一個環境容易衝突，所以分兩個虛擬環境跑，**結果會自動合併**到同一份 `outputs/summary.json`。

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
pip install "paddlepaddle<3.3" paddleocr   # 3.3.0 在 CPU 上有 bug，見 §3.3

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

其他用法：`python run.py --only easyocr`（只跑某個方法）、`python run.py --fresh`（不合併舊結果，重新開始）。
沒安裝的方法會自動跳過，原因寫在 `outputs/summary.json` 的 `skipped`，網頁上也會列出來。

| 檔案 | 內容 |
|---|---|
| `fetch_images.py` | 產生合成圖與標準答案、從 Commons 搜尋下載圖片、記錄來源與授權 |
| `run.py` | 跑各個方法，輸出疊圖、`summary.json`，有標準答案時算分數 |
| `make_gallery.py` | 整理成單檔網頁，圖片內嵌。**會包含 `images/my/` 的照片，分享前注意** |
| `outputs/<圖名>/` | `original`、`gt`（合成圖才有）、每個方法一張疊圖 |
