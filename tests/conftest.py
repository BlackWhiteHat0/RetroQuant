"""讓 pytest 找得到 src/ 底下的 retroquant 套件。
之後專案有 pyproject.toml 並用 `pip install -e .` 安裝時，這個檔案可以刪掉。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
