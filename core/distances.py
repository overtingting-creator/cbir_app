"""Các độ đo khoảng cách: một truy vấn q (D,) so với cả ma trận X (N,D). Nhỏ = giống."""
import numpy as np

EPS = 1e-10


def euclidean(q, X):
    return np.sqrt(((X - q) ** 2).sum(1))


def manhattan(q, X):
    return np.abs(X - q).sum(1)


def chi_square(q, X):
    return 0.5 * ((X - q) ** 2 / (X + q + EPS)).sum(1)


def intersection(q, X):
    """Giao histogram -> khoảng cách = 1 - sim (histogram đã chuẩn hóa L1)."""
    return 1.0 - np.minimum(X, q).sum(1) / max(q.sum(), EPS)


def bhattacharyya(q, X):
    bc = np.sqrt(X * q).sum(1) / np.sqrt(max(q.sum(), EPS) * np.maximum(X.sum(1), EPS))
    return np.sqrt(np.maximum(1.0 - bc, 0.0))


def cosine(q, X):
    num = X @ q
    den = np.linalg.norm(X, axis=1) * np.linalg.norm(q) + EPS
    return 1.0 - num / den


def mahalanobis_factory(X):
    """Mahalanobis với hiệp phương sai của CSDL. Làm trắng X một lần: d = ||(y - q) W||."""
    cov = np.cov(X.T) + 1e-6 * np.eye(X.shape[1])
    lam, V = np.linalg.eigh(cov)
    W = V / np.sqrt(np.maximum(lam, 1e-12))
    Xw = X @ W

    def mahalanobis(q, Y):
        Yw = Xw if Y is X else Y @ W
        return np.sqrt(((Yw - q @ W) ** 2).sum(1))
    return mahalanobis


DISTANCES = {
    "Euclidean": euclidean,
    "Manhattan": manhattan,
    "Chi-square": chi_square,
    "Giao histogram": intersection,
    "Bhattacharyya": bhattacharyya,
    "Cosine": cosine,
}


def get_distance(name, X=None):
    if name == "Mahalanobis":
        return mahalanobis_factory(X)
    return DISTANCES[name]


def all_names():
    return list(DISTANCES) + ["Mahalanobis"]
