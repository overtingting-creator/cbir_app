"""Ma trận khoảng cách và các chỉ số đánh giá: P@k, R@k, AP/mAP, PR, k-NN accuracy, confusion matrix."""
import numpy as np
from .fusion import fusion_weights


def component_matrices(index, Qblocks, color_dist, shape_dist="Chi-square", deep_dist="Cosine",
                       texture_dist="Chi-square", bovw_dist="Chi-square"):
    """Ma trận khoảng cách (Nq, N) đã chuẩn hóa cho từng khối. Tính 1 lần, ghép trọng số sau."""
    nq = len(Qblocks["color"])
    names = {"color": color_dist, "shape": shape_dist, "deep": deep_dist,
             "texture": texture_dist, "bovw": bovw_dist}
    out = {}
    for b in Qblocks:
        if b in index.blocks:
            out[b] = np.stack([index.block_distance(b, Qblocks[b][i], names[b]) for i in range(nq)])
    return out


def combine(comp, w_shape=0.0, w_deep=0.0, w_texture=0.0, w_bovw=0.0, weights=None):
    w = fusion_weights(list(comp), w_shape, w_deep, w_texture, w_bovw, weights)
    D = 0.0
    for b, wb in w.items():
        if wb > 0:
            D = D + wb * comp[b]
    return D


def metrics_from_D(D, labels, n_classes, ks=(1, 5, 10), knn_k=5, weighted=False, self_exclude=True, qidx=None):
    """D: (Nq, N), truy vấn i ứng với ảnh i của CSDL khi self_exclude=True."""
    D = D.copy()
    nq, n = D.shape
    qidx = np.arange(nq) if qidx is None else np.asarray(qidx)
    if self_exclude:
        D[np.arange(nq), qidx] = np.inf
    order = np.argsort(D, axis=1, kind="stable")
    if self_exclude:
        order = order[:, : n - 1]
    m = order.shape[1]
    ql = labels[qidx]
    rel = labels[order] == ql[:, None]
    n_rel = np.maximum(rel.sum(1), 1)
    cum = rel.cumsum(1)
    prec = cum / np.arange(1, m + 1)
    rec = cum / n_rel[:, None]
    ap = (prec * rel).sum(1) / n_rel

    res = {"mAP": float(ap.mean()), "AP": ap}
    for k in ks:
        res[f"P@{k}"] = float(prec[:, k - 1].mean())
        res[f"R@{k}"] = float(rec[:, k - 1].mean())
    kmax = min(30, m)
    res["P_curve"] = prec[:, :kmax].mean(0)

    levels = np.linspace(0, 1, 11)
    pm = np.maximum.accumulate(prec[:, ::-1], axis=1)[:, ::-1]
    pr = []
    for r in levels:
        mask = rec >= r - 1e-12
        first = mask.argmax(1)
        pr.append(pm[np.arange(nq), first].mean())
    res["PR_recall"], res["PR_prec"] = levels, np.array(pr)

    top = order[:, :knn_k]
    labs = labels[top]
    dist = np.take_along_axis(D, top, axis=1)
    w = 1.0 / (dist + 1e-9) if weighted else np.ones_like(dist)
    votes = np.zeros((nq, n_classes))
    for c in range(n_classes):
        votes[:, c] = ((labs == c) * w).sum(1)
    pred = votes.argmax(1)
    conf = np.zeros((n_classes, n_classes), int)
    np.add.at(conf, (ql, pred), 1)
    res["acc"] = float((pred == ql).mean())
    res["confusion"], res["pred"], res["order"] = conf, pred, order
    res["per_class_AP"] = np.array([ap[ql == c].mean() if (ql == c).any() else np.nan for c in range(n_classes)])
    return res


def summary_row(res, ks=(1, 5, 10)):
    row = {"mAP": res["mAP"]}
    for k in ks:
        row[f"P@{k}"] = res[f"P@{k}"]
    row["kNN acc"] = res["acc"]
    return row
