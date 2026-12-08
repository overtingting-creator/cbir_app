"""Giải thích vì sao hai ảnh được coi là giống / khác nhau."""
import colorsys
import numpy as np
from .fusion import fusion_weights, dist_kwargs


def block_contributions(index, qblocks, j, cfg):
    """Đóng góp (đã nhân trọng số) của từng khối vào khoảng cách tổng tới ảnh j. Khối nhỏ = góp ít khoảng cách = giống."""
    kw = dist_kwargs(cfg)
    present = [b for b in index.blocks if b in qblocks]
    w = fusion_weights(present, kw["w_shape"], kw["w_deep"], kw["w_texture"], kw["w_bovw"], kw["weights"])
    names = {"color": kw["color_dist"], "shape": kw["shape_dist"], "texture": kw["texture_dist"],
             "bovw": kw["bovw_dist"], "deep": kw["deep_dist"]}
    rows = []
    for b, wb in w.items():
        if wb > 0:
            d = float(index.block_distance(b, qblocks[b], names[b])[j])
            rows.append({"Khối": b, "Trọng số": wb, "Khoảng cách chuẩn hóa": d, "Đóng góp (w·d)": wb * d})
    return rows


def bin_rgb(space, bins, flat_idx):
    a, b, c = np.unravel_index(flat_idx, bins)
    if space == "HSV":
        r, g, bl = colorsys.hsv_to_rgb((a + .5) / bins[0], (b + .5) / bins[1], (c + .5) / bins[2])
    else:
        r, g, bl = (a + .5) / bins[0], (b + .5) / bins[1], (c + .5) / bins[2]
    return int(255 * r), int(255 * g), int(255 * bl)


def bin_label(space, bins, flat_idx):
    a, b, c = np.unravel_index(flat_idx, bins)
    if space == "HSV":
        return (f"H {int(360 * a / bins[0])}–{int(360 * (a + 1) / bins[0])}°, "
                f"S {int(100 * b / bins[1])}–{int(100 * (b + 1) / bins[1])}%, "
                f"V {int(100 * c / bins[2])}–{int(100 * (c + 1) / bins[2])}%")
    return (f"R {int(256 * a / bins[0])}–{int(256 * (a + 1) / bins[0])}, "
            f"G {int(256 * b / bins[1])}–{int(256 * (b + 1) / bins[1])}, "
            f"B {int(256 * c / bins[2])}–{int(256 * (c + 1) / bins[2])}")


def color_bin_explanation(q, r, space, bins, top=6):
    """Với histogram toàn ảnh: các bin màu CHUNG nhiều nhất (min(p,q)) và các bin KHÁC nhiều nhất (|p−q|)."""
    overlap = np.minimum(q, r)
    diff = q - r
    out = {"shared": [], "different": []}
    for i in np.argsort(-overlap)[:top]:
        if overlap[i] > 0:
            out["shared"].append({"rgb": bin_rgb(space, bins, i), "label": bin_label(space, bins, i),
                                  "query": float(q[i]), "result": float(r[i]), "shared": float(overlap[i])})
    for i in np.argsort(-np.abs(diff))[:top]:
        if abs(diff[i]) > 0:
            out["different"].append({"rgb": bin_rgb(space, bins, i), "label": bin_label(space, bins, i),
                                     "query": float(q[i]), "result": float(r[i]), "diff": float(diff[i])})
    out["overlap_total"] = float(overlap.sum())
    return out
