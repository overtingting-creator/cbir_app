"""Chỉ mục ảnh, xếp hạng top-k và phân lớp k-NN."""
import numpy as np
from .distances import get_distance
from .fusion import fusion_weights

EPS = 1e-9


class Index:
    """Lưu các khối đặc trưng của CSDL. Khối nào trong `standardize` sẽ được z-score trước khi so khoảng cách."""

    def __init__(self, blocks, labels, paths, class_names, standardize=()):
        self.blocks = blocks
        self.labels = np.asarray(labels)
        self.paths = list(paths)
        self.class_names = list(class_names)
        self.standardize = set(standardize)
        self._stat = {}
        self.view = {}
        for k, X in blocks.items():
            if k in self.standardize:
                mu, sd = X.mean(0), X.std(0) + 1e-9
                self._stat[k] = (mu, sd)
                self.view[k] = (X - mu) / sd
            else:
                self.view[k] = X
        self._fn, self._scale = {}, {}

    @property
    def n(self):
        return len(self.labels)

    def prep(self, bname, q):
        if bname in self._stat:
            mu, sd = self._stat[bname]
            return (q - mu) / sd
        return q

    def _dist_fn(self, bname, dname):
        key = (bname, dname)
        if key not in self._fn:
            self._fn[key] = get_distance(dname, self.view[bname])
        return self._fn[key]

    def scale(self, bname, dname):
        """Hệ số chuẩn hóa = khoảng cách trung bình giữa các cặp ảnh trong CSDL (để cộng màu + hình)."""
        key = (bname, dname)
        if key not in self._scale:
            rng = np.random.default_rng(0)
            sel = rng.choice(self.n, size=min(self.n, 60), replace=False)
            fn, X = self._dist_fn(bname, dname), self.view[bname]
            self._scale[key] = max(float(np.mean([fn(X[i], X).mean() for i in sel])), 1e-12)
        return self._scale[key]

    def block_distance(self, bname, q, dname):
        """Khoảng cách đã chuẩn hóa của một khối: (N,)."""
        qv = self.prep(bname, q)
        return self._dist_fn(bname, dname)(qv, self.view[bname]) / self.scale(bname, dname)

    def distances(self, qblocks, color_dist, shape_dist="Chi-square", w_shape=0.5, w_deep=0.0, deep_dist="Cosine",
                  w_texture=0.0, w_bovw=0.0, texture_dist="Chi-square", bovw_dist="Chi-square", weights=None):
        """d = tổng trọng số * khoảng cách đã chuẩn hóa thang của từng khối (xem core/fusion.py)."""
        present = [b for b in self.blocks if b in qblocks]
        w = fusion_weights(present, w_shape, w_deep, w_texture, w_bovw, weights)
        names = {"color": color_dist, "shape": shape_dist, "texture": texture_dist,
                 "bovw": bovw_dist, "deep": deep_dist}
        d = np.zeros(self.n)
        for b, wb in w.items():
            if wb > 0:
                d += wb * self.block_distance(b, qblocks[b], names[b])
        return d


def rank(d, k, exclude=None):
    d = d.copy()
    if exclude is not None:
        d[exclude] = np.inf
    return np.argsort(d, kind="stable")[:k]


def knn_vote(d, labels, n_classes, k, weighted=False, exclude=None):
    """Trả về (nhãn dự đoán, vector phiếu bầu theo lớp)."""
    idx = rank(d, k, exclude)
    w = 1.0 / (d[idx] + EPS) if weighted else np.ones(len(idx))
    votes = np.bincount(labels[idx], weights=w, minlength=n_classes)
    return int(votes.argmax()), votes


def rocchio(index, qblocks, rel_idx, nonrel_idx, alpha=1.0, beta=0.75, gamma=0.15):
    """Relevance feedback: q' = a*q + b*mean(rel) - g*mean(nonrel), áp dụng cho từng khối."""
    out = {}
    for k, q in qblocks.items():
        X = index.blocks[k]
        nq = alpha * q
        if len(rel_idx):
            nq = nq + beta * X[rel_idx].mean(0)
        if len(nonrel_idx):
            nq = nq - gamma * X[nonrel_idx].mean(0)
        if k == "deep":
            n = np.linalg.norm(nq)
            nq = nq / n if n > 0 else q
        elif k not in index.standardize:
            nq = np.maximum(nq, 0.0)
            s = nq.sum()
            nq = nq / s if s > 0 else q
        out[k] = nq
    return out
