"""Các thí nghiệm so sánh (trả DataFrame để hiển thị và xuất CSV cho báo cáo chương 3)."""
import time
import numpy as np
import pandas as pd
from .featcache import get_blocks, compute_blocks
from .retrieval import Index
from .fusion import dist_kwargs, fusion_weights
from . import learnw
from .evaluate import component_matrices, combine, metrics_from_D, summary_row
from . import transforms as T

KS = (1, 5, 10)


def _w(cfg):
    """(w_shape, w_deep, w_texture, w_bovw) hiệu lực theo cấu hình."""
    return (cfg.get("w_shape", 0.5) if cfg.get("use_shape") else 0.0,
            cfg.get("w_deep", 0.5) if cfg.get("use_deep") else 0.0,
            cfg.get("w_texture", 0.2) if cfg.get("use_texture") else 0.0,
            cfg.get("w_bovw", 0.2) if cfg.get("use_bovw") else 0.0)


def _comp(idx, cfg, qblocks=None):
    return component_matrices(idx, qblocks or idx.blocks, cfg["color_dist"], cfg.get("shape_dist", "Chi-square"),
                              cfg.get("deep_dist", "Cosine"), cfg.get("texture_dist", "Chi-square"),
                              cfg.get("bovw_dist", "Chi-square"))


def _comb(comp, cfg):
    return combine(comp, *_w(cfg), weights=cfg.get("weights"))


def make_index(ds, cfg, cache_dir="cache", progress=None):
    cfg = {**cfg, "ds_key": ds.key}
    blocks = get_blocks(ds, cfg, cache_dir, progress)
    std = ("color",) if cfg.get("color_mode") == "moments" else ()
    return Index(blocks, ds.labels, ds.paths, ds.class_names, standardize=std)


def evaluate_config(ds, cfg, cache_dir="cache", progress=None, index=None):
    """Leave-one-out trên toàn bộ CSDL với cấu hình cfg. Trả (metrics, index)."""
    idx = index or make_index(ds, cfg, cache_dir, progress)
    D = _comb(_comp(idx, cfg), cfg)
    res = metrics_from_D(D, ds.labels, ds.n_classes, KS, cfg.get("k", 5), cfg.get("weighted", False))
    return res, idx


def _prog(progress, i, n):
    if progress:
        progress((i + 1) / n)


def exp_bins(ds, base, presets, progress=None):
    rows = []
    for i, (space, bins) in enumerate(presets):
        cfg = {**base, "space": space, "bins": bins, "color_mode": "global", "use_shape": False, "use_deep": False, "use_texture": False, "use_bovw": False, "weights": None}
        res, _ = evaluate_config(ds, cfg)
        rows.append({"Không gian": space, "Bins": "x".join(map(str, bins)),
                     "Số chiều": int(np.prod(bins)), **summary_row(res)})
        _prog(progress, i, len(presets))
    return pd.DataFrame(rows)


def exp_distances(ds, base, names, progress=None):
    cfg = {**base, "use_shape": False, "use_deep": False, "use_texture": False, "use_bovw": False, "weights": None}
    idx = make_index(ds, cfg)
    rows = []
    for i, nm in enumerate(names):
        t0 = time.perf_counter()
        res, _ = evaluate_config(ds, {**cfg, "color_dist": nm}, index=idx)
        dt = (time.perf_counter() - t0) / ds.n * 1000
        rows.append({"Độ đo": nm, **summary_row(res), "ms/truy vấn": round(dt, 2)})
        _prog(progress, i, len(names))
    return pd.DataFrame(rows)


def exp_k(ds, base, ks, progress=None):
    cfg = {**base}
    idx = make_index(ds, cfg)
    D = _comb(_comp(idx, cfg), cfg)
    rows = []
    for i, k in enumerate(ks):
        for wtd in (False, True):
            r = metrics_from_D(D, ds.labels, ds.n_classes, KS, k, wtd)
            rows.append({"k": k, "Bỏ phiếu": "có trọng số" if wtd else "đa số", "kNN acc": r["acc"]})
        _prog(progress, i, len(ks))
    return pd.DataFrame(rows)


def exp_color_modes(ds, base, progress=None):
    modes = [("Toàn ảnh", {"color_mode": "global"}),
             ("Lưới 2x2", {"color_mode": "grid", "grid": 2}),
             ("Lưới 3x3", {"color_mode": "grid", "grid": 3}),
             ("Color moments", {"color_mode": "moments"})]
    rows = []
    for i, (nm, extra) in enumerate(modes):
        dist = base["color_dist"]
        if extra["color_mode"] == "moments" and dist in ("Chi-square", "Giao histogram", "Bhattacharyya"):
            dist = "Euclidean"
        res, idx = evaluate_config(ds, {**base, **extra, "color_dist": dist, "use_shape": False, "use_deep": False, "use_texture": False, "use_bovw": False, "weights": None})
        rows.append({"Biểu diễn màu": nm, "Độ đo": dist, "Số chiều": idx.blocks["color"].shape[1], **summary_row(res)})
        _prog(progress, i, len(modes))
    return pd.DataFrame(rows)


def exp_shape(ds, base, weights, progress=None):
    """Trước/sau khi thêm hình dạng + quét trọng số."""
    cfg = {**base, "use_shape": True, "use_deep": False, "use_texture": False, "use_bovw": False, "weights": None, "color_mode": "global"}
    idx = make_index(ds, cfg)
    comp = component_matrices(idx, idx.blocks, cfg["color_dist"], cfg.get("shape_dist", "Chi-square"))
    rows = []
    for i, w in enumerate(weights):
        r = metrics_from_D(combine(comp, w), ds.labels, ds.n_classes, KS, cfg.get("k", 5), cfg.get("weighted", False))
        rows.append({"w_shape": round(float(w), 2), **summary_row(r)})
        _prog(progress, i, len(weights))
    return pd.DataFrame(rows)


def tune_split(ds, base, weights, seed=0):
    """Chọn w_shape trên tập validation (50% truy vấn), báo cáo trên tập test (50% còn lại) để tránh rò rỉ."""
    cfg = {**base, "use_shape": True, "use_deep": False, "use_texture": False, "use_bovw": False, "weights": None, "color_mode": "global"}
    idx = make_index(ds, cfg)
    comp = component_matrices(idx, idx.blocks, cfg["color_dist"], cfg.get("shape_dist", "Chi-square"))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ds.n)
    val, test = perm[: ds.n // 2], perm[ds.n // 2:]

    def sub_metrics(D, q):
        Dq = D[q].copy()
        Dq[np.arange(len(q)), q] = np.inf
        order = np.argsort(Dq, axis=1)[:, : ds.n - 1]
        rel = ds.labels[order] == ds.labels[q][:, None]
        prec = rel.cumsum(1) / np.arange(1, ds.n)
        nrel = np.maximum(rel.sum(1), 1)
        return float(((prec * rel).sum(1) / nrel).mean())

    rows = []
    for w in weights:
        D = combine(comp, w)
        rows.append({"w_shape": round(float(w), 2), "mAP (validation)": sub_metrics(D, val),
                     "mAP (test)": sub_metrics(D, test)})
    df = pd.DataFrame(rows)
    best = df.loc[df["mAP (validation)"].idxmax(), "w_shape"]
    return df, float(best)


def exp_robust(ds, base, tname, values, n_queries=200, progress=None, seed=0):
    """Biến đổi ảnh truy vấn, CSDL giữ nguyên. Truy vấn là ảnh i đã biến đổi, loại chính ảnh i gốc khỏi kết quả."""
    fn, _, _ = T.TRANSFORMS[tname]
    cfg = {**base, "ds_key": ds.key}
    idx = make_index(ds, cfg)
    rng = np.random.default_rng(seed)
    qidx = np.sort(rng.choice(ds.n, size=min(n_queries, ds.n), replace=False))
    rows = []
    for i, v in enumerate(values):
        q_imgs = np.stack([fn(ds.images[j], v) for j in qidx])
        qb = compute_blocks(q_imgs, cfg)
        D = _comb(_comp(idx, cfg, qb), cfg)
        r = metrics_from_D(D, ds.labels, ds.n_classes, KS, cfg.get("k", 5), cfg.get("weighted", False), qidx=qidx)
        rows.append({"Tham số": v, **summary_row(r)})
        _prog(progress, i, len(values))
    return pd.DataFrame(rows)


def exp_timing(ds, base, names, progress=None):
    cfg = {**base, "use_shape": True, "use_deep": False}
    n_img = min(ds.n, 50)
    t0 = time.perf_counter()
    compute_blocks(ds.images[:n_img], {**cfg, "use_shape": False})
    t_color = (time.perf_counter() - t0) / n_img * 1000
    t0 = time.perf_counter()
    for im in ds.images[:n_img]:
        from .features import extract_shape
        extract_shape(im, cfg)
    t_shape = (time.perf_counter() - t0) / n_img * 1000
    idx = make_index(ds, {**cfg, "use_shape": False})
    X = idx.view["color"]
    rows = []
    for i, nm in enumerate(names):
        from .distances import get_distance
        fn = get_distance(nm, X)
        for mult in (1, 5, 20):
            Xb = np.tile(X, (mult, 1))
            q = X[0]
            fn(q, Xb)
            t0 = time.perf_counter()
            for _ in range(5):
                fn(q, Xb)
            rows.append({"Độ đo": nm, "Kích thước CSDL": len(Xb),
                         "ms/truy vấn": round((time.perf_counter() - t0) / 5 * 1000, 3)})
        _prog(progress, i, len(names))
    meta = {"Trích đặc trưng màu (ms/ảnh)": round(t_color, 2), "Trích đặc trưng hình dạng (ms/ảnh)": round(t_shape, 2)}
    return pd.DataFrame(rows), meta


# ====================== MỞ RỘNG: học sâu, query expansion ======================
def exp_deep_compare(ds, base, models, weights, progress=None):
    """So sánh cổ điển / học sâu / kết hợp trên cùng bộ đánh giá leave-one-out.
    Trả (bảng tóm tắt, bảng quét w_deep)."""
    summ, sweep = [], []
    for mi, m in enumerate(models):
        cfg = {**base, "use_shape": True, "use_deep": True, "deep_model": m, "use_texture": False, "use_bovw": False, "weights": None, "color_mode": "global"}
        idx = make_index(ds, cfg, progress=(lambda f, mi=mi: progress((mi + f) / len(models))) if progress else None)
        comp = _comp(idx, cfg)
        ws = cfg.get("w_shape", 0.3)

        def ev(D):
            return summary_row(metrics_from_D(D, ds.labels, ds.n_classes, KS, cfg.get("k", 5), cfg.get("weighted", False)))
        if mi == 0:
            summ.append({"Phương pháp": "Chỉ màu (histogram)", **ev(combine(comp, 0, 0))})
            summ.append({"Phương pháp": f"Màu + hình dạng (w={ws:.2f})", **ev(combine(comp, ws, 0))})
        summ.append({"Phương pháp": f"{m} (chỉ học sâu)", **ev(combine(comp, 0, 1))})
        for w in weights:
            row = ev(combine(comp, ws, w))
            sweep.append({"Mô hình": m, "w_deep": round(float(w), 2), **row})
        best = max((r for r in sweep if r["Mô hình"] == m), key=lambda r: r["mAP"])
        summ.append({"Phương pháp": f"Cổ điển + {m} (w_deep={best['w_deep']})",
                     **{k: best[k] for k in ("mAP", "P@1", "P@5", "P@10", "kNN acc")}})
        _prog(progress, mi, len(models))
    return pd.DataFrame(summ), pd.DataFrame(sweep)


def exp_query_expansion(ds, base, ms, progress=None):
    """Query expansion: q' = trung bình (q + m láng giềng gần nhất), rồi truy vấn lại.
    Cả hai lần truy vấn đều loại chính ảnh truy vấn (leave-one-out)."""
    idx = make_index(ds, base)
    kw = dist_kwargs(base)
    d0 = np.stack([idx.distances({b: X[i] for b, X in idx.blocks.items()}, **kw) for i in range(ds.n)])
    rows = []
    for mi, m in enumerate(ms):
        if m == 0:
            D = d0
        else:
            D = np.empty_like(d0)
            for i in range(ds.n):
                dd = d0[i].copy()
                dd[i] = np.inf
                top = np.argsort(dd)[:m]
                q2 = {b: (X[i] + X[top].sum(0)) / (m + 1) for b, X in idx.blocks.items()}
                D[i] = idx.distances(q2, **kw)
        r = metrics_from_D(D, ds.labels, ds.n_classes, KS, base.get("k", 5), base.get("weighted", False))
        rows.append({"m (số láng giềng thêm vào)": m, **summary_row(r)})
        _prog(progress, mi, len(ms))
    return pd.DataFrame(rows)


# ====================== KHỐI BỔ SUNG, HỌC TRỌNG SỐ, CHÉO BỘ DỮ LIỆU ======================
BLOCK_NAMES = {"color": "Màu", "shape": "Hình dạng", "texture": "Kết cấu", "bovw": "BoVW", "deep": "Học sâu"}


def _all_blocks_cfg(base, deep=False):
    return {**base, "use_shape": True, "use_texture": True, "use_bovw": True, "use_deep": deep, "weights": None,
            "color_mode": "global"}


def exp_blocks(ds, base, progress=None):
    """Ablation: từng khối riêng lẻ và các tổ hợp (trọng số cố định, ghi rõ trong bảng)."""
    cfg = _all_blocks_cfg(base)
    idx = make_index(ds, cfg, progress=(lambda f: progress(0.6 * f)) if progress else None)
    comp = _comp(idx, cfg)
    combos = [("Chỉ màu", {"color": 1}), ("Chỉ hình dạng", {"shape": 1}), ("Chỉ kết cấu", {"texture": 1}),
              ("Chỉ BoVW", {"bovw": 1}),
              ("Màu + hình dạng", {"color": .7, "shape": .3}),
              ("Màu + kết cấu", {"color": .7, "texture": .3}),
              ("Màu + BoVW", {"color": .7, "bovw": .3}),
              ("Màu + hình + kết cấu", {"color": .5, "shape": .25, "texture": .25}),
              ("Màu + hình + BoVW", {"color": .5, "shape": .25, "bovw": .25}),
              ("Màu + hình + kết cấu + BoVW", {"color": .4, "shape": .2, "texture": .2, "bovw": .2})]
    rows = []
    for i, (name, w) in enumerate(combos):
        r = metrics_from_D(combine(comp, weights=w), ds.labels, ds.n_classes, KS, cfg.get("k", 5), cfg.get("weighted", False))
        rows.append({"Cấu hình": name, "Trọng số": ", ".join(f"{BLOCK_NAMES[b]} {v:g}" for b, v in w.items()),
                     **summary_row(r)})
        if progress:
            progress(0.6 + 0.4 * (i + 1) / len(combos))
    return pd.DataFrame(rows)


def exp_learn_weights(ds, base, seed=0, step=0.25, include_deep=False, progress=None):
    """So sánh các cách chọn trọng số: học trên 50% truy vấn (train), báo cáo trên 50% còn lại (test).
    Trả (bảng mAP, bảng trọng số, dict trọng số logistic đã chuẩn hóa)."""
    cfg = _all_blocks_cfg(base, include_deep)
    idx = make_index(ds, cfg, progress=(lambda f: progress(0.5 * f)) if progress else None)
    comp = _comp(idx, cfg)
    blocks = list(comp)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ds.n)
    tr, te = np.sort(perm[: ds.n // 2]), np.sort(perm[ds.n // 2:])

    def score(w):
        D = sum(wi * comp[b] for b, wi in w.items() if wi > 0)
        return learnw.ap_mean(D[tr], ds.labels, tr), learnw.ap_mean(D[te], ds.labels, te)

    strategies = {}
    for b in blocks:
        strategies[f"Chỉ {BLOCK_NAMES[b] if b in ("bovw", "deep") else BLOCK_NAMES[b].lower()}"] = {x: float(x == b) for x in blocks}
    strategies["Trọng số bằng nhau"] = {b: 1.0 / len(blocks) for b in blocks}
    strategies["Cấu hình thanh bên (chọn tay)"] = fusion_weights(blocks, *_w(cfg))
    if progress:
        progress(0.6)
    grid_w, _ = learnw.grid_search(comp, ds.labels, tr, step)
    strategies[f"Quét lưới (bước {step:g}, chọn trên train)"] = grid_w
    if progress:
        progress(0.8)
    X, y, bl = learnw.sample_pairs(comp, ds.labels, tr, seed=seed)
    w_arr, loss = learnw.fit_logistic_nonneg(X, y)
    logit_w = dict(zip(bl, w_arr))
    strategies["Hồi quy logistic (học trên train)"] = logit_w
    rows, wrows = [], []
    for name, w in strategies.items():
        a, b_ = score(w)
        rows.append({"Phương pháp": name, "mAP (train)": a, "mAP (test)": b_})
        wrows.append({"Phương pháp": name, **{BLOCK_NAMES[b]: round(float(w.get(b, 0)), 3) for b in blocks}})
    if progress:
        progress(1.0)
    return pd.DataFrame(rows), pd.DataFrame(wrows), {b: float(v) for b, v in logit_w.items()}


def _random_map(labels):
    n = len(labels)
    cnt = np.bincount(labels)
    return float(((cnt[labels] - 1) / (n - 1)).mean())


def exp_cross_dataset(datasets, configs, progress=None):
    """Chạy cùng các cấu hình trên nhiều bộ dữ liệu. datasets: {tên: Dataset}; configs: {tên: cfg đầy đủ}."""
    rows, total, done = [], len(datasets) * len(configs), 0
    for dn, d in datasets.items():
        for cn, c in configs.items():
            res, _ = evaluate_config(d, c)
            rows.append({"Bộ dữ liệu": dn, "Cấu hình": cn, "Số ảnh": d.n, "Số lớp": d.n_classes,
                         **summary_row(res), "mAP ngẫu nhiên": _random_map(d.labels)})
            done += 1
            _prog(progress, done - 1, total)
    return pd.DataFrame(rows)
