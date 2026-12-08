"""Bag of Visual Words: SIFT dày (RootSIFT) + K-Means tự cài đặt + histogram từ vựng.

Tự cài đặt: k-means++ khởi tạo, vòng lặp Lloyd, gán từ vựng, histogram.
Dùng OpenCV cho bộ mô tả SIFT (không cài lại SIFT).
"""
import os
import numpy as np
import cv2

_SIFT = None
_VOCAB = {}


def _sift():
    global _SIFT
    if _SIFT is None:
        _SIFT = cv2.SIFT_create()
    return _SIFT


def dense_sift(rgb, step=8, size=16):
    """Bộ mô tả SIFT lấy mẫu dày trên lưới (step px), mỗi điểm cỡ `size`. Trả (n,128) RootSIFT."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    kps = [cv2.KeyPoint(float(x), float(y), float(size))
           for y in range(size // 2, h - size // 2 + 1, step)
           for x in range(size // 2, w - size // 2 + 1, step)]
    _, d = _sift().compute(gray, kps)
    if d is None:
        return np.zeros((0, 128), np.float32)
    d = d / (np.abs(d).sum(1, keepdims=True) + 1e-9)        # RootSIFT: L1 rồi căn bậc hai
    return np.sqrt(d).astype(np.float32)


def assign(X, C, chunk=20000):
    """Chỉ số tâm gần nhất cho từng vector (chia khối để tiết kiệm RAM)."""
    c2 = (C ** 2).sum(1)
    out = np.empty(len(X), np.int32)
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk]
        d = (x ** 2).sum(1)[:, None] - 2 * x @ C.T + c2[None]
        out[i:i + chunk] = d.argmin(1)
    return out


def kmeans(X, k, iters=25, seed=0):
    """K-Means: khởi tạo k-means++ rồi lặp Lloyd tới khi tâm gần như không đổi."""
    X = np.asarray(X, np.float32)
    rng = np.random.default_rng(seed)
    k = min(k, len(X))
    idx = [int(rng.integers(len(X)))]
    d2 = ((X - X[idx[0]]) ** 2).sum(1)
    for _ in range(1, k):
        s = d2.sum()
        j = int(rng.choice(len(X), p=d2 / s)) if s > 0 else int(rng.integers(len(X)))
        idx.append(j)
        d2 = np.minimum(d2, ((X - X[j]) ** 2).sum(1))
    C = X[idx].copy()
    for _ in range(iters):
        a = assign(X, C)
        cnt = np.bincount(a, minlength=k)
        newC = np.zeros_like(C)
        for dim in range(X.shape[1]):
            newC[:, dim] = np.bincount(a, weights=X[:, dim], minlength=k)
        nz = cnt > 0
        newC[nz] /= cnt[nz, None]
        if (~nz).any():                                    # tâm rỗng -> bốc lại ngẫu nhiên
            newC[~nz] = X[rng.choice(len(X), int((~nz).sum()))]
        shift = float(np.abs(newC - C).max())
        C = newC
        if shift < 1e-5:
            break
    return C


def encode(desc, C):
    """Histogram từ vựng (k,) chuẩn hóa L1 của các bộ mô tả của một ảnh."""
    h = np.bincount(assign(desc, C), minlength=len(C)).astype(np.float64) if len(desc) else np.zeros(len(C))
    return h / max(h.sum(), 1.0)


def encode_images(images, C, step=8, progress=None):
    out = []
    for i, im in enumerate(images):
        out.append(encode(dense_sift(im, step), C))
        if progress and i % 20 == 0:
            progress((i + 1) / len(images))
    return np.stack(out)


def _paths(ds_key, k, step, cache_dir):
    return (os.path.join(cache_dir, f"{ds_key}_bovwvocab_k{k}_s{step}.npy"),
            os.path.join(cache_dir, f"{ds_key}_bovw_k{k}_s{step}.npy"))


def load_vocab(ds_key, k, step, cache_dir="cache"):
    key = (ds_key, k, step)
    if key in _VOCAB:
        return _VOCAB[key]
    p = _paths(ds_key, k, step, cache_dir)[0]
    if os.path.exists(p):
        _VOCAB[key] = np.load(p)
        return _VOCAB[key]
    raise FileNotFoundError("Chưa có từ vựng BoVW cho bộ dữ liệu này. Hãy bật BoVW ở thanh bên để xây từ vựng trước.")


def build_vocab(images, k, step, max_desc=60000, per_image=64, seed=0, progress=None):
    rng = np.random.default_rng(seed)
    pool = []
    for i, im in enumerate(images):
        d = dense_sift(im, step)
        if len(d):
            pool.append(d[rng.choice(len(d), min(per_image, len(d)), replace=False)])
        if progress and i % 20 == 0:
            progress(0.5 * (i + 1) / len(images))
    X = np.concatenate(pool)
    if len(X) > max_desc:
        X = X[rng.choice(len(X), max_desc, replace=False)]
    return kmeans(X, k, seed=seed)


def get_bovw(ds, k=200, step=8, cache_dir="cache", progress=None):
    """Histogram BoVW (N,k) của cả CSDL; xây (và cache) từ vựng nếu chưa có."""
    vp, hp = _paths(ds.key, k, step, cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    if os.path.exists(vp):
        C = load_vocab(ds.key, k, step, cache_dir)
    else:
        C = build_vocab(ds.images, k, step, progress=progress)
        np.save(vp, C)
        _VOCAB[(ds.key, k, step)] = C
    if os.path.exists(hp):
        return np.load(hp)
    H = encode_images(ds.images, C, step,
                      (lambda f: progress(0.5 + 0.5 * f)) if progress else None)
    np.save(hp, H)
    return H
