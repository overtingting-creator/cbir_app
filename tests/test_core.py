import os, sys
import numpy as np
import cv2
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from core.colorspace import rgb_to_hsv
from core.features import rgb_hist, hsv_hist, sobel, edge_orient_hist
from core import distances as D
from core.evaluate import metrics_from_D
from core.retrieval import rank, knn_vote

rng = np.random.default_rng(0)
IMG = rng.integers(0, 256, (48, 48, 3), dtype=np.uint8)


def test_hsv_matches_opencv():
    ref = cv2.cvtColor(IMG.astype(np.float32) / 255, cv2.COLOR_RGB2HSV)
    mine = rgb_to_hsv(IMG)
    dh = np.abs(mine[..., 0] - ref[..., 0]); dh = np.minimum(dh, 360 - dh)
    assert dh.max() < 1e-2 and np.abs(mine[..., 1:] - ref[..., 1:]).max() < 1e-5


def test_hist_normalised_and_single_color():
    flat = np.full((16, 16, 3), (200, 30, 30), np.uint8)
    for h in (hsv_hist(flat), rgb_hist(flat)):
        assert abs(h.sum() - 1) < 1e-12 and (h > 0).sum() == 1


def test_sobel_matches_opencv():
    g = IMG.mean(2)
    _, _, gx, gy = sobel(g)
    r = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    assert np.abs(gx - r).max() < 1e-9


def test_distances_zero_on_self_and_symmetric():
    X = np.stack([hsv_hist(rng.integers(0, 256, (24, 24, 3), dtype=np.uint8)) for _ in range(6)])
    for f in D.DISTANCES.values():
        assert abs(f(X[0], X)[0]) < 1e-6
        assert abs(f(X[0], X[1:2])[0] - f(X[1], X[0:1])[0]) < 1e-9


def test_metrics_perfect_and_knn():
    labels = np.repeat(np.arange(3), 5)
    Dm = (labels[:, None] != labels[None, :]).astype(float) + rng.random((15, 15)) * 0.01
    Dm = (Dm + Dm.T) / 2
    r = metrics_from_D(Dm, labels, 3, ks=(1, 4), knn_k=3)
    assert r["mAP"] == 1.0 and r["P@4"] == 1.0 and r["acc"] == 1.0
    pred, _ = knn_vote(Dm[0], labels, 3, 3, exclude=0)
    assert pred == 0 and 0 not in rank(Dm[0], 5, exclude=0)


def test_edge_hist_normalised():
    h = edge_orient_hist(IMG)
    assert abs(h[:-1].sum() - 1) < 1e-9
