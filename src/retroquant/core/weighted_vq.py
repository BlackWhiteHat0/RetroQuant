"""加權 K-Means 色彩量化（色票）。規格：docs/SPEC.md §4.4、docs/ARCHITECTURE.md §4.4。

目標函數：J = Σᵢ wᵢ · ‖xᵢ − μ_{cᵢ}‖²

- 分配步驟：cᵢ ← argminₖ ‖xᵢ − μₖ‖²（wᵢ 在 argmin 中抵消，所以分配不直接受權重影響）
- 更新步驟：μₖ ← Σ wᵢxᵢ / Σ wᵢ（權重真正發揮作用的地方：高權重像素把群中心拉向自己）
- 初始化：加權 k-means++，高權重區域比較容易拿到初始群中心
- 空群：重新種在 wᵢ·D²ᵢ 最大的像素（目前最「虧」的重要像素）

權重全為 1 時，完全等於標準 K-Means（FR-03）。

用法：
    from retroquant.core.weighted_vq import quantize
    vq = quantize(img_u8 / 255, W, K=16)        # W：(H,W) float32，None 表示全為 1
    recon = vq.palette[vq.labels]                # (H,W,3) uint8
"""

from __future__ import annotations

import numpy as np

from retroquant.types import VQResult

MAX_K = 256


# ---------------------------------------------------------------- 距離

def _nearest(X: np.ndarray, mu: np.ndarray, chunk: int = 262_144) -> tuple[np.ndarray, np.ndarray]:
    """每個 x 找最近的 μ。回傳 (索引 int64, 平方距離 float32)。

    用 ‖x−μ‖² = ‖x‖² − 2x·μ + ‖μ‖² 搭配矩陣乘法，並分塊計算：
    N=393k、K=256 時完整的 N×K 矩陣約 400 MB，分塊後每塊只要 chunk×K。
    """
    N = len(X)
    mu = mu.astype(np.float32, copy=False)
    mu2 = (mu * mu).sum(1)
    idx = np.empty(N, np.int64)
    d2 = np.empty(N, np.float32)
    for s in range(0, N, chunk):
        x = X[s:s + chunk]
        D = mu2[None, :] - 2.0 * (x @ mu.T)          # 省略 ‖x‖²：不影響 argmin
        k = D.argmin(1)
        idx[s:s + chunk] = k
        # 距離本身用直接相減重算：展開式在 float32 下會有抵消誤差，讓 J 看起來沒有單調下降
        diff = x - mu[k]
        d2[s:s + chunk] = (diff * diff).sum(1)
    return idx, d2


# ---------------------------------------------------------------- 初始化

def _kmeans_pp(X: np.ndarray, w: np.ndarray, K: int, rng: np.random.Generator) -> np.ndarray:
    """加權 k-means++：第一個中心依 w 抽，之後依 w·D² 抽。"""
    mu = np.empty((K, 3), np.float32)
    mu[0] = X[rng.choice(len(X), p=w / w.sum())]
    D2 = ((X - mu[0]) ** 2).sum(1)
    for k in range(1, K):
        p = w * D2
        s = p.sum()
        # 不同顏色比 K 少時 p 會全為 0：隨便挑一點（之後會變成重複色，不影響結果）
        i = rng.choice(len(X), p=p / s) if s > 0 else rng.integers(len(X))
        mu[k] = X[i]
        D2 = np.minimum(D2, ((X - mu[k]) ** 2).sum(1))
    return mu


# ---------------------------------------------------------------- 主要函式

def fit(
    X: np.ndarray,
    w: np.ndarray,
    K: int,
    *,
    max_iter: int = 50,
    tol: float = 1e-4,
    seed: int = 0,
    n_fit: int = 200_000,
    init: str = "kmeans++",
) -> tuple[np.ndarray, list[float]]:
    """加權 K-Means。

    X：(N,3) float32，範圍 0～1；w：(N,) 非負權重。
    回傳 (浮點色票 (K,3) float32、每輪 J 的紀錄)。J 一定單調不增。

    n_fit：為了速度先均勻抽樣這麼多像素來找色票（保留各自的權重，不依權重抽樣，避免權重算兩次）。
    """
    X, w = _check_xw(X, w)
    if not 1 <= K <= MAX_K:
        raise ValueError(f"K 要在 1～{MAX_K} 之間，拿到 {K}")
    if init not in ("kmeans++", "random"):
        raise ValueError(f"init 只能是 'kmeans++' 或 'random'，拿到 {init!r}")

    rng = np.random.default_rng(seed)
    N = len(X)
    if N > n_fit:
        idx = rng.choice(N, size=n_fit, replace=False)
        Xf, wf = X[idx], w[idx]
    else:
        Xf, wf = X, w
    if wf.sum() <= 0:                                  # 抽到的全是 0 權重：退回均勻權重
        wf = np.ones_like(wf)

    if init == "kmeans++":
        mu = _kmeans_pp(Xf, wf, K, rng)
    else:
        mu = Xf[rng.choice(len(Xf), size=K, replace=len(Xf) < K)].copy()

    history: list[float] = []
    J_prev = np.inf
    for _ in range(max_iter):
        c, d2 = _nearest(Xf, mu)
        J = float((wf.astype(np.float64) * d2).sum())
        history.append(J)

        # 更新步驟：每一群的加權平均（bincount 一次算完所有群）
        sw = np.bincount(c, weights=wf, minlength=K)
        for j in range(3):
            num = np.bincount(c, weights=wf * Xf[:, j], minlength=K)
            mu[:, j] = np.where(sw > 0, num / np.maximum(sw, 1e-12), mu[:, j])

        # 空群（或權重全為 0 的群）：重新種在 w·D² 最大的像素
        # 一次有好幾個空群時，每種一個新中心就更新距離，避免全部種到同一個遠方的群
        empty = np.flatnonzero(sw <= 0)
        if len(empty):
            D2 = d2.copy()
            for k in empty:
                score = wf * D2
                i = int(score.argmax())
                if score[i] <= 0:
                    break                              # 每個像素都已經完全對到，沒有可以改善的地方
                mu[k] = Xf[i]
                D2 = np.minimum(D2, ((Xf - Xf[i]) ** 2).sum(1))

        if J == 0 or (J_prev - J) / J_prev < tol:
            break
        J_prev = J

    return np.clip(mu, 0.0, 1.0).astype(np.float32), history


def assign(X: np.ndarray, palette_u8: np.ndarray, chunk: int = 262_144) -> np.ndarray:
    """每個像素找最近的色票索引。用 uint8 色票計算，確保和解碼端一致。回傳 (N,) uint8。"""
    X = np.ascontiguousarray(X, np.float32).reshape(-1, 3)
    palette_u8 = np.asarray(palette_u8)
    if palette_u8.dtype != np.uint8 or palette_u8.ndim != 2 or palette_u8.shape[1] != 3:
        raise ValueError(f"色票要是 (K,3) uint8，拿到 {palette_u8.dtype} {palette_u8.shape}")
    if not 1 <= len(palette_u8) <= MAX_K:
        raise ValueError(f"色票數要在 1～{MAX_K} 之間，拿到 {len(palette_u8)}")
    idx, _ = _nearest(X, palette_u8.astype(np.float32) / 255.0, chunk)
    return idx.astype(np.uint8)


def quantize(img_f: np.ndarray, W: np.ndarray | None, K: int, **kw) -> VQResult:
    """便利函式：攤平 → fit → 色票轉 uint8 → assign → 還原形狀。

    img_f：(H,W,3) float32，範圍 0～1（uint8 影像請先 /255）。
    W：(H,W) 權重圖；None 表示全為 1（等於標準 K-Means）。
    其他參數（max_iter、tol、seed、n_fit、init）直接傳給 fit。
    """
    img_f = np.asarray(img_f)
    if img_f.ndim != 3 or img_f.shape[2] != 3:
        raise ValueError(f"影像要是 (H,W,3)，拿到 {img_f.shape}")
    if img_f.dtype == np.uint8:
        raise ValueError("quantize 要 0～1 的浮點影像，uint8 影像請先除以 255")
    H, Wd = img_f.shape[:2]
    X = np.ascontiguousarray(img_f, np.float32).reshape(-1, 3)
    if W is None:
        w = np.ones(len(X), np.float32)
    else:
        W = np.asarray(W)
        if W.shape != (H, Wd):
            raise ValueError(f"權重圖要是 {(H, Wd)}，拿到 {W.shape}")
        w = W.reshape(-1)

    mu, history = fit(X, w, K, **kw)
    palette_u8 = np.round(mu * 255.0).astype(np.uint8)
    labels = assign(X, palette_u8).reshape(H, Wd)
    return VQResult(palette=palette_u8, labels=labels, history=history, n_iter=len(history))


def _check_xw(X: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.ascontiguousarray(X, np.float32)
    if X.ndim != 2 or X.shape[1] != 3 or len(X) == 0:
        raise ValueError(f"X 要是 (N,3)，拿到 {X.shape}")
    w = np.ascontiguousarray(w, np.float32).reshape(-1)
    if len(w) != len(X):
        raise ValueError(f"w 的長度 {len(w)} 和像素數 {len(X)} 不同")
    if not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("權重不能是負數、NaN 或無限大")
    if w.sum() <= 0:
        raise ValueError("權重不能全為 0")
    return X, w
