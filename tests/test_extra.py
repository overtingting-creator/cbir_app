"""Kiểm thử các khối bổ sung: kết hợp tổng quát, LBP, K-Means/BoVW, học trọng số, giải thích, tìm kiếm lai."""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from core.fusion import fusion_weights, BLOCKS
from core.texture import lbp_hist
from core import bovw, learnw, experiments as E
from core.hybrid import color_coverage, hybrid_scores, compose
from core.explain import color_bin_explanation, block_contributions
from core.features import hsv_hist
from core.dataset import make_demo, load_folder

_tmp = tempfile.mkdtemp()
make_demo(os.path.join(_tmp, "d"), per_class=12, size=64)
DS = load_folder(os.path.join(_tmp, "d"), 64)
BASE = {"space": "HSV", "bins": (8, 4, 4), "color_mode": "global", "color_dist": "Chi-square",
        "shape_dist": "Chi-square", "k": 5, "w_shape": 0.3, "w_texture": 0.2, "w_bovw": 0.2,
        "bovw_k": 20, "bovw_step": 8, "deep_dist": "Cosine"}


def test_fusion_matches_legacy_formula():
    ws, wd = 0.3, 0.5
    w = fusion_weights(["color", "shape", "deep"], ws, wd)
    assert abs(w["color"] - (1 - wd) * (1 - ws)) < 1e-12 and abs(w["shape"] - (1 - wd) * ws) < 1e-12 and w["deep"] == wd
    w = fusion_weights(["color", "shape"], 0.3)
    assert abs(w["shape"] - 0.3) < 1e-12 and abs(w["color"] - 0.7) < 1e-12
    for args in [(0.3, 0.5, 0.2, 0.2), (1, 1, 0.9, 0.9), (0, 0, 1, 1)]:
        assert abs(sum(fusion_weights(BLOCKS, *args).values()) - 1) < 1e-12
    w = fusion_weights(["color", "bovw"], weights={"color": 3, "bovw": 1, "deep": 9})
    assert abs(w["bovw"] - 0.25) < 1e-12 and "deep" not in w


def test_lbp_properties():
    g = np.random.default_rng(0).random((24, 24)) * 255
    h = lbp_hist(g)
    assert h.shape == (59,) and abs(h.sum() - 1) < 1e-12
    assert np.allclose(h, lbp_hist(g + 30)) and np.allclose(h, lbp_hist(g * 2))
    assert (lbp_hist(np.full((10, 10), 5.0)) > 0).sum() == 1
    assert lbp_hist(g, grid=2).shape == (236,)


def test_kmeans_and_bovw():
    rng = np.random.default_rng(0)
    centers = np.array([[0, 0], [10, 10], [-10, 8]], float)
    X = np.concatenate([c + rng.normal(0, .3, (100, 2)) for c in centers])
    C = bovw.kmeans(X, 3)
    assert max(min(np.linalg.norm(c - cc) for cc in C) for c in centers) < 0.2
    d = bovw.dense_sift(DS.images[0])
    assert d.shape[1] == 128 and d.shape[0] > 10
    H = bovw.get_bovw(DS, 20, 8, cache_dir=_tmp)
    assert H.shape == (DS.n, 20) and np.allclose(H.sum(1), 1)


def test_learned_weights_prefer_informative_block():
    rng = np.random.default_rng(0)
    n = 60
    labels = np.repeat(np.arange(3), 20)
    same = labels[:, None] == labels[None, :]
    good = np.where(same, 0.3, 1.5) + rng.normal(0, .1, (n, n))
    noise = rng.random((n, n)) * 2
    comp = {"color": (good + good.T) / 2, "shape": (noise + noise.T) / 2}
    X, y, bl = learnw.sample_pairs(comp, labels, np.arange(n))
    w, _ = learnw.fit_logistic_nonneg(X, y)
    assert w[bl.index("color")] > 0.8 and abs(w.sum() - 1) < 1e-9
    gw, m = learnw.grid_search(comp, labels, np.arange(n), 0.25)
    assert gw["color"] >= 0.75 and m > 0.9


def test_hybrid_color_and_compose():
    bins = (16, 4, 4)
    red = np.full((8, 8, 3), (220, 30, 30), np.uint8)
    blue = np.full((8, 8, 3), (30, 30, 220), np.uint8)
    H = np.stack([hsv_hist(red, bins), hsv_hist(blue, bins)])
    cov = color_coverage(H, bins, (210, 40, 40))
    assert cov[0] > 0.7 and cov[1] < 0.05 and cov[0] > 10 * cov[1]
    s = hybrid_scores(np.array([0.1, 0.9]), cov, 1.0)
    assert s[0] > s[1]
    v = compose(np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 1.0)
    assert abs(np.linalg.norm(v) - 1) < 1e-9


def test_explain_and_experiments():
    cfg = {**BASE, "use_shape": True, "use_texture": True, "use_bovw": True, "use_deep": False, "weights": None}
    idx = E.make_index(DS, cfg, cache_dir=_tmp)
    q = {k: v[0] for k, v in idx.blocks.items()}
    rows = block_contributions(idx, q, 1, cfg)
    assert {r["Khối"] for r in rows} == {"color", "shape", "texture", "bovw"}
    ex = color_bin_explanation(q["color"], idx.blocks["color"][1], "HSV", (8, 4, 4))
    assert 0 <= ex["overlap_total"] <= 1 and ex["shared"]
    df = E.exp_blocks(DS, BASE)
    assert len(df) == 10 and df["mAP"].between(0, 1).all()
    dm, dw, lw = E.exp_learn_weights(DS, BASE)
    assert abs(sum(lw.values()) - 1) < 1e-9 and "mAP (test)" in dm
    cross = E.exp_cross_dataset({"a": DS, "b": DS}, {"c": {**BASE, "use_shape": False, "weights": {"color": 1}}})
    assert len(cross) == 2 and abs(cross.iloc[0]["mAP"] - cross.iloc[1]["mAP"]) < 1e-12
