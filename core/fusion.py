"""Trọng số kết hợp các khối đặc trưng (màu, hình dạng, kết cấu, BoVW, học sâu).

Quy ước tương thích ngược (đúng với các phiên bản trước):
  - hai khối "extra" (kết cấu, BoVW) lấy trực tiếp phần trọng số w_texture, w_bovw;
  - phần còn lại (1 - w_texture - w_bovw) chia cho màu / hình dạng / học sâu như cũ:
        màu : hình : sâu = (1-wd)(1-ws) : (1-wd)ws : wd
  - nếu có `weights` (dict khối -> trọng số) thì dùng đúng dict đó (tự chuẩn hóa tổng = 1).
"""

BLOCKS = ("color", "shape", "texture", "bovw", "deep")


def fusion_weights(blocks, w_shape=0.0, w_deep=0.0, w_texture=0.0, w_bovw=0.0, weights=None):
    """Trả dict {khối: trọng số} (tổng = 1) cho các khối đang có mặt."""
    blocks = [b for b in BLOCKS if b in blocks]
    if weights:
        w = {b: max(float(weights.get(b, 0.0)), 0.0) for b in blocks}
        s = sum(w.values())
        if s > 0:
            return {b: v / s for b, v in w.items()}
    wd = w_deep if "deep" in blocks else 0.0
    ws = w_shape if "shape" in blocks else 0.0
    wt = w_texture if "texture" in blocks else 0.0
    wb = w_bovw if "bovw" in blocks else 0.0
    extra = wt + wb
    if extra > 1.0:
        wt, wb, extra = wt / extra, wb / extra, 1.0
    base = 1.0 - extra
    w = {"color": base * (1 - wd) * (1 - ws), "shape": base * (1 - wd) * ws,
         "deep": base * wd, "texture": wt, "bovw": wb}
    return {b: w[b] for b in blocks}


def dist_kwargs(cfg):
    """Tham số truyền cho Index.distances từ một cấu hình cfg."""
    return dict(
        color_dist=cfg["color_dist"],
        shape_dist=cfg.get("shape_dist", "Chi-square"),
        w_shape=cfg.get("w_shape", 0.5) if cfg.get("use_shape") else 0.0,
        w_deep=cfg.get("w_deep", 0.5) if cfg.get("use_deep") else 0.0,
        deep_dist=cfg.get("deep_dist", "Cosine"),
        w_texture=cfg.get("w_texture", 0.2) if cfg.get("use_texture") else 0.0,
        w_bovw=cfg.get("w_bovw", 0.2) if cfg.get("use_bovw") else 0.0,
        texture_dist=cfg.get("texture_dist", "Chi-square"),
        bovw_dist=cfg.get("bovw_dist", "Chi-square"),
        weights=cfg.get("weights"),
    )
