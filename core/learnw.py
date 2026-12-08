"""Học trọng số kết hợp các khối đặc trưng.

Bài toán: cho các ma trận khoảng cách đã chuẩn hóa d_k(i, j) của từng khối k, tìm w_k >= 0 (tổng = 1)
sao cho d = sum_k w_k d_k xếp ảnh cùng lớp lên đầu.
  - quét lưới: thử mọi tổ hợp trọng số bước `step`, chọn mAP cao nhất trên tập huấn luyện;
  - hồi quy logistic có ràng buộc w >= 0 (tự cài, Adam): P(cùng lớp) = sigmoid(b - sum_k w_k d_k).
"""
import itertools
import numpy as np


def ap_mean(D, labels, qidx):
    """mAP cho các truy vấn qidx; D (len(qidx), N); loại chính ảnh truy vấn."""
    D = D.copy()
    nq, n = D.shape
    D[np.arange(nq), qidx] = np.inf
    order = np.argsort(D, axis=1, kind="stable")[:, : n - 1]
    rel = labels[order] == labels[qidx][:, None]
    nrel = np.maximum(rel.sum(1), 1)
    prec = rel.cumsum(1) / np.arange(1, n)
    return float(((prec * rel).sum(1) / nrel).mean())


def sample_pairs(comp, labels, train_q, n_neg=3, seed=0):
    """Mẫu (đặc trưng khoảng cách theo khối, nhãn cùng lớp) từ các truy vấn huấn luyện."""
    rng = np.random.default_rng(seed)
    blocks = list(comp)
    n = len(labels)
    X, y = [], []
    for i in train_q:
        same = labels == labels[i]
        pos = np.where(same & (np.arange(n) != i))[0]
        neg_all = np.where(~same)[0]
        neg = rng.choice(neg_all, size=min(len(neg_all), n_neg * max(len(pos), 1)), replace=False)
        js = np.concatenate([pos, neg])
        X.append(np.stack([comp[b][i, js] for b in blocks], 1))
        y.append(np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]))
    return np.vstack(X), np.concatenate(y), blocks


def fit_logistic_nonneg(X, y, iters=1500, lr=0.03, l2=1e-4):
    """Hồi quy logistic cân bằng lớp với w >= 0 (chiếu về miền không âm sau mỗi bước Adam)."""
    n, d = X.shape
    npos = max(float(y.sum()), 1.0)
    nneg = max(float(n - y.sum()), 1.0)
    sw = np.where(y == 1, 0.5 / npos, 0.5 / nneg)
    w, b = np.full(d, 1.0 / d), 1.0
    mw, vw, mb, vb = np.zeros(d), np.zeros(d), 0.0, 0.0
    b1, b2, eps = 0.9, 0.999, 1e-8
    loss = np.nan
    for t in range(1, iters + 1):
        z = b - X @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        err = (p - y) * sw
        gw = -(X.T @ err) + l2 * w
        gb = err.sum()
        mw, vw = b1 * mw + (1 - b1) * gw, b2 * vw + (1 - b2) * gw ** 2
        mb, vb = b1 * mb + (1 - b1) * gb, b2 * vb + (1 - b2) * gb ** 2
        w = np.maximum(w - lr * (mw / (1 - b1 ** t)) / (np.sqrt(vw / (1 - b2 ** t)) + eps), 0.0)
        b = b - lr * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + eps)
    pc = np.clip(p, 1e-9, 1 - 1e-9)
    loss = float(-(sw * (y * np.log(pc) + (1 - y) * np.log(1 - pc))).sum())
    s = w.sum()
    return (w / s if s > 0 else np.full(d, 1.0 / d)), loss


def compositions(nb, units):
    """Mọi cách chia `units` phần cho nb khối (số nguyên >= 0)."""
    for c in itertools.product(range(units + 1), repeat=nb - 1):
        if sum(c) <= units:
            yield c + (units - sum(c),)


def grid_search(comp, labels, train_q, step=0.25):
    blocks = list(comp)
    units = max(int(round(1 / step)), 1)
    sub = {b: comp[b][train_q] for b in blocks}
    best, best_map = None, -1.0
    for c in compositions(len(blocks), units):
        w = np.array(c, float) / units
        D = sum(wi * sub[b] for wi, b in zip(w, blocks) if wi > 0)
        m = ap_mean(D, labels, train_q)
        if m > best_map:
            best, best_map = w, m
    return dict(zip(blocks, best)), best_map
