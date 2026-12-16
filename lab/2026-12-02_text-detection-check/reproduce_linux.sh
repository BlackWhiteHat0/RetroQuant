#!/usr/bin/env bash
# 文字偵測實驗：Linux（Ubuntu）一鍵重現。說明見 README §6.2。
#
# 用法（在任何目錄都可以）：
#   bash lab/2026-12-02_text-detection-check/reproduce_linux.sh               # 完整重現
#   bash lab/2026-12-02_text-detection-check/reproduce_linux.sh --no-commons  # 不下載 Wikimedia 圖片
#   bash lab/2026-12-02_text-detection-check/reproduce_linux.sh --skip-install # 環境已裝好，只重跑
#
# 環境變數：
#   PYTHON=/path/to/python3.12   指定 Python 3.12（預設依序找 python3.12、~/.local/python3.12/bin/python3.12）

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
FETCH_ARGS=()
SKIP_INSTALL=0
for a in "$@"; do
  case "$a" in
    --no-commons)   FETCH_ARGS+=(--no-commons) ;;
    --skip-install) SKIP_INSTALL=1 ;;
    *) echo "不認得的參數：$a" >&2; exit 2 ;;
  esac
done

# ---- 找 Python 3.12（PaddlePaddle 3.2.x 沒有 3.13 以上的輪子）
PY="${PYTHON:-}"
if [[ -z "$PY" ]]; then
  for c in python3.12 "$HOME/.local/python3.12/bin/python3.12"; do
    if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
if [[ -z "$PY" ]] || ! "$PY" -c 'import sys; assert sys.version_info[:2] == (3, 12)' 2>/dev/null; then
  echo "找不到 Python 3.12。Ubuntu 24.04 內建；26.04 請見 README §6.2 的安裝方式，或用 PYTHON=... 指定。" >&2
  exit 1
fi
echo "使用 $("$PY" --version)：$PY"

# ---- 系統套件檢查（只提醒，不自動 sudo）
if [[ -z "$(fc-list :lang=zh 2>/dev/null)" ]]; then
  echo "提醒：找不到中文字型，合成圖只會畫英文。安裝：sudo apt install fonts-noto-cjk" >&2
fi
if [[ "$(ldconfig -p 2>/dev/null)" != *libGL.so.1* ]]; then
  echo "提醒：缺 libGL.so.1，Paddle 環境的 opencv 會載入失敗。安裝：sudo apt install libgl1 libglib2.0-0t64" >&2
fi

cd "$ROOT"

# ---- 步驟 1：主環境（.venv）
if [[ $SKIP_INSTALL -eq 0 ]]; then
  [[ -d .venv ]] || "$PY" -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r Requirement/requirements_torch_cpu.txt
  .venv/bin/pip install -q -r "$HERE/requirements.txt"
  # easyocr 會順便裝 opencv-python，和專案規定的 headless 版衝突
  if .venv/bin/pip show -q opencv-python >/dev/null 2>&1; then
    .venv/bin/pip uninstall -q -y opencv-python
    .venv/bin/pip install -q --force-reinstall --no-deps opencv-python-headless
  fi
fi

cd "$HERE"
"$ROOT/.venv/bin/python" fetch_images.py "${FETCH_ARGS[@]}"
"$ROOT/.venv/bin/python" run.py --fresh

# ---- 步驟 2：Paddle 環境（.venv-paddle）
cd "$ROOT"
if [[ $SKIP_INSTALL -eq 0 ]]; then
  [[ -d .venv-paddle ]] || "$PY" -m venv .venv-paddle
  .venv-paddle/bin/pip install -q --upgrade pip
  .venv-paddle/bin/pip install -q "paddlepaddle<3.3" paddleocr   # 3.3.0 在 CPU 上有 bug，見 §3.4
fi
cd "$HERE"
"$ROOT/.venv-paddle/bin/python" run.py --only ppocrv6 --only ppocrv5

# ---- 步驟 3：網頁
"$ROOT/.venv/bin/python" make_gallery.py
echo
echo "完成：$HERE/outputs/gallery.html（用 xdg-open 開啟）"
