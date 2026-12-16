"""全員共用的資料格式（docs/ARCHITECTURE.md §3.2）。"""

from __future__ import annotations

from dataclasses import dataclass

from numpy import ndarray


@dataclass(frozen=True)
class Maps:
    S: ndarray | None        # (H,W) float32；關閉語意分支時為 None
    E: ndarray | None        # (H,W) float32；關閉邊緣分支時為 None
    W: ndarray               # (H,W) float32；平均值 = 1


@dataclass(frozen=True)
class VQResult:
    palette: ndarray         # (K,3) uint8（已四捨五入）
    labels: ndarray          # (H,W) uint8
    history: list[float]     # 每輪的 J
    n_iter: int


@dataclass(frozen=True)
class RQResult:
    original: ndarray        # (H,W,3) uint8
    recon: ndarray           # (H,W,3) uint8 = palette[labels]
    maps: Maps
    vq: VQResult
    rq_bytes: bytes          # 編碼後的檔案內容
