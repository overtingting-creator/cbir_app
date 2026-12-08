"""Kiểm thử tích hợp khối học sâu bằng bộ nhúng GIẢ (không cần PyTorch)."""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from core import deep
from core.dataset import make_demo, load_folder
from core import experiments as E
from core.retrieval import rocchio

_tmp = tempfile.mkdtemp()
make_demo(os.path.join(_tmp, "d"), per_class=12, size=64)
DS = load_folder(os.path.join(_tmp, "d"), 64)


def fake_embed(images, key, batch=32, progress=None):
    x = images.reshape(len(images), 8, 8, 8, 8, 3).mean((2, 4)).reshape(len(images), -1).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


deep.embed = fake_embed
BASE = {"space": "HSV", "bins": (8, 4, 4), "color_mode": "global", "use_shape": True, "w_shape": 0.3,
        "color_dist": "Chi-square", "shape_dist": "Chi-square", "k": 5, "use_deep": False,
        "deep_model": "DINOv2 ViT-S/14", "w_deep": 0.5, "deep_dist": "Cosine"}


def test_backward_compatible_without_deep():
    r0, _ = E.evaluate_config(DS, BASE, cache_dir=_tmp)
    r1, _ = E.evaluate_config(DS, {**BASE, "w_deep": 0.9}, cache_dir=_tmp)   # w_deep bị bỏ qua khi use_deep=False
    assert abs(r0["mAP"] - r1["mAP"]) < 1e-12


def test_deep_block_and_weights():
    cfg = {**BASE, "use_deep": True}
    idx = E.make_index(DS, cfg, cache_dir=_tmp)
    assert idx.blocks["deep"].shape == (DS.n, 192)
    q = {k: v[0] for k, v in idx.blocks.items()}
    d_deep = idx.distances(q, "Chi-square", "Chi-square", 0.3, 1.0)
    d_cls = idx.distances(q, "Chi-square", "Chi-square", 0.3, 0.0)
    assert not np.allclose(d_deep, d_cls) and d_deep[0] < 1e-6
    r_mid, _ = E.evaluate_config(DS, cfg, cache_dir=_tmp)
    assert 0 <= r_mid["mAP"] <= 1


def test_exp_deep_compare_and_qe():
    summ, sweep = E.exp_deep_compare(DS, BASE, ["DINOv2 ViT-S/14"], [0, 0.5, 1])
    assert len(summ) == 4 and len(sweep) == 3
    qe = E.exp_query_expansion(DS, BASE, [0, 2])
    base_map = E.evaluate_config(DS, BASE, cache_dir=_tmp)[0]["mAP"]
    assert abs(qe.iloc[0]["mAP"] - base_map) < 1e-9


def test_rocchio_deep_unit_norm():
    idx = E.make_index(DS, {**BASE, "use_deep": True}, cache_dir=_tmp)
    q = {k: v[0] for k, v in idx.blocks.items()}
    out = rocchio(idx, q, [1, 2], [20])
    assert abs(np.linalg.norm(out["deep"]) - 1) < 1e-6 and abs(out["color"].sum() - 1) < 1e-9
