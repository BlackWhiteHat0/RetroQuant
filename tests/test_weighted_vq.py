"""色票（加權 K-Means）的測試。執行：python -m pytest tests/test_weighted_vq.py -v"""

import numpy as np
import pytest

from retroquant.core.weighted_vq import _nearest, assign, fit, quantize
from retroquant.types import VQResult


def gradient_img(h=60, w=80, seed=0):
    """藍色漸層背景加一點雜訊。"""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
    img = np.concatenate([0.1 + 0.2 * t, 0.2 + 0.3 * t, 0.5 + 0.4 * t], axis=2).repeat(h, 0)
    return np.clip(img + rng.normal(0, 0.01, img.shape), 0, 1).astype(np.float32)


def with_text(img, color=(0.9, 0.1, 0.1)):
    """在左上角放一小塊「文字」（約 4% 的像素），回傳 (影像, 文字遮罩)。"""
    img = img.copy()
    m = np.zeros(img.shape[:2], bool)
    m[5:10, 5:35] = True
    img[m] = color
    return img, m


# ---------------------------------------------------------------- 輸出格式

def test_quantize_output_format():
    img = gradient_img()
    vq = quantize(img, None, K=8)
    assert isinstance(vq, VQResult)
    assert vq.palette.shape == (8, 3) and vq.palette.dtype == np.uint8
    assert vq.labels.shape == img.shape[:2] and vq.labels.dtype == np.uint8
    assert vq.labels.max() < 8
    assert vq.n_iter == len(vq.history) >= 1


def test_recon_uses_uint8_palette():
    img = gradient_img()
    vq = quantize(img, None, K=6)
    recon = vq.palette[vq.labels]
    assert recon.shape == img.shape and recon.dtype == np.uint8


# ---------------------------------------------------------------- 演算法性質

def test_history_is_monotone_non_increasing():
    img, m = with_text(gradient_img())
    W = np.where(m, 8.0, 1.0).astype(np.float32)
    vq = quantize(img, W, K=5, max_iter=100, tol=0)
    h = np.array(vq.history)
    assert np.all(np.diff(h) <= 1e-5 * h[0])     # 容許 float32 的捨入誤差


def test_same_seed_same_result():
    img = gradient_img()
    a, b = quantize(img, None, K=8, seed=3), quantize(img, None, K=8, seed=3)
    np.testing.assert_array_equal(a.palette, b.palette)
    np.testing.assert_array_equal(a.labels, b.labels)


def test_uniform_weights_equal_standard_kmeans():
    """FR-03：權重全為 1 就是標準 K-Means。"""
    img = gradient_img()
    a = quantize(img, None, K=8)
    b = quantize(img, np.ones(img.shape[:2], np.float32), K=8)
    c = quantize(img, np.full(img.shape[:2], 5.0, np.float32), K=8)   # 全部同一個常數也一樣
    np.testing.assert_array_equal(a.palette, b.palette)
    np.testing.assert_array_equal(a.labels, b.labels)
    np.testing.assert_array_equal(a.palette, c.palette)


def test_k1_is_weighted_mean():
    X = np.array([[0, 0, 0], [1, 1, 1]], np.float32)
    mu, _ = fit(X, np.array([3.0, 1.0]), K=1)
    np.testing.assert_allclose(mu[0], [0.25, 0.25, 0.25], atol=1e-6)


def blocks_with_text(seed=0):
    """三大塊背景（各約 32%）加一小塊紅字（約 4%）。K=3 時，標準 K-Means 會把 3 色都給背景。"""
    rng = np.random.default_rng(seed)
    img = np.zeros((60, 90, 3), np.float32)
    img[:, :30] = (0.1, 0.2, 0.5)
    img[:, 30:60] = (0.2, 0.6, 0.3)
    img[:, 60:] = (0.6, 0.6, 0.6)
    m = np.zeros(img.shape[:2], bool)
    m[25:31, 10:80] = True
    img[m] = (0.9, 0.1, 0.1)
    return np.clip(img + rng.normal(0, 0.01, img.shape), 0, 1).astype(np.float32), m


def test_weights_protect_important_region():
    """核心主張：重要區域（文字）加權後，那裡的顏色誤差明顯變小。"""
    img, m = blocks_with_text()
    W = np.where(m, 20.0, 1.0).astype(np.float32)

    def roi_err(vq):
        recon = vq.palette[vq.labels].astype(np.float32) / 255
        return float(((recon - img) ** 2)[m].mean())

    plain = quantize(img, None, K=3)
    weighted = quantize(img, W, K=3)
    assert roi_err(weighted) < 0.1 * roi_err(plain)
    # 代價：背景的誤差會變大（這就是「把顏色讓給重要區域」）
    def bg_err(vq):
        recon = vq.palette[vq.labels].astype(np.float32) / 255
        return float(((recon - img) ** 2)[~m].mean())
    assert bg_err(weighted) > bg_err(plain)


def test_fewer_colors_than_k_no_nan():
    """只有 3 種顏色卻要 8 色：不能出現 NaN，而且要能完全還原。"""
    colors = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], np.uint8)
    img_u8 = colors[np.arange(30 * 40).reshape(30, 40) % 3]
    vq = quantize(img_u8 / 255.0, None, K=8)
    assert np.isfinite(vq.history).all()
    np.testing.assert_array_equal(vq.palette[vq.labels], img_u8)


def test_empty_cluster_is_reseeded(monkeypatch):
    """初始化時故意讓 6 個中心全部疊在同一點，第一輪會有 5 個空群；重種後仍要找到全部 6 群。"""
    import retroquant.core.weighted_vq as vq_mod

    rng = np.random.default_rng(0)
    centers = rng.random((6, 3)).astype(np.float32)
    X = np.repeat(centers, 200, axis=0) + rng.normal(0, 0.005, (1200, 3)).astype(np.float32)
    monkeypatch.setattr(vq_mod, "_kmeans_pp", lambda X, w, K, rng: np.repeat(X[:1], K, axis=0).copy())
    mu, hist = fit(X, np.ones(len(X)), K=6, max_iter=100)
    assert np.isfinite(mu).all()
    _, d2 = _nearest(centers, mu)
    assert d2.max() < 0.01                     # 6 群都被找到


def test_n_fit_subsampling_still_works():
    img = gradient_img(120, 160)
    vq = quantize(img, None, K=8, n_fit=2000)
    recon = vq.palette[vq.labels].astype(np.float32) / 255
    assert ((recon - img) ** 2).mean() < 0.002


def test_close_to_sklearn():
    """和 sklearn 的加權 K-Means 比較最後的 J（只在測試用，不能當核心實作）。"""
    sk = pytest.importorskip("sklearn.cluster")
    img, m = with_text(gradient_img(seed=2))
    X = img.reshape(-1, 3)
    w = np.where(m, 10.0, 1.0).reshape(-1).astype(np.float32)
    mu, hist = fit(X, w, K=6, tol=1e-6, max_iter=200)
    km = sk.KMeans(n_clusters=6, n_init=10, random_state=0).fit(X, sample_weight=w)
    _, d2 = _nearest(X, mu)
    ours = float((w * d2).sum())
    assert ours <= km.inertia_ * 1.05


# ---------------------------------------------------------------- assign

def test_assign_chunked_equals_bruteforce():
    rng = np.random.default_rng(0)
    X = rng.random((5000, 3)).astype(np.float32)
    pal = (rng.random((16, 3)) * 255).astype(np.uint8)
    got = assign(X, pal, chunk=777)
    D = ((X[:, None, :] - pal[None].astype(np.float32) / 255) ** 2).sum(2)
    np.testing.assert_array_equal(got, D.argmin(1).astype(np.uint8))


def test_k256_labels_fit_in_uint8():
    rng = np.random.default_rng(0)
    img = rng.random((64, 64, 3)).astype(np.float32)
    vq = quantize(img, None, K=256, max_iter=3)
    assert vq.palette.shape == (256, 3) and vq.labels.dtype == np.uint8


# ---------------------------------------------------------------- 輸入檢查

@pytest.mark.parametrize("K", [0, 257])
def test_bad_k(K):
    with pytest.raises(ValueError):
        quantize(gradient_img(), None, K=K)


def test_bad_weights():
    img = gradient_img()
    with pytest.raises(ValueError):
        quantize(img, -np.ones(img.shape[:2], np.float32), K=4)
    with pytest.raises(ValueError):
        quantize(img, np.zeros(img.shape[:2], np.float32), K=4)
    with pytest.raises(ValueError):
        quantize(img, np.ones((3, 3), np.float32), K=4)


def test_uint8_image_rejected():
    with pytest.raises(ValueError):
        quantize((gradient_img() * 255).astype(np.uint8), None, K=4)
