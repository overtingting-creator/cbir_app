"""Tìm kiếm lai: kết hợp điểm văn bản (CLIP) với điều kiện màu, hoặc ảnh mẫu + văn bản."""
import colorsys
import numpy as np


def color_coverage(H, bins, rgb, sigma=(25.0, 0.25, 0.30)):
    """Độ phủ màu mục tiêu của từng ảnh: tổng khối lượng histogram HSV nằm gần màu `rgb`.
    H: (N, prod(bins)) histogram HSV toàn ảnh theo thứ tự (h, s, v). Trả (N,) trong [0, 1]."""
    th, ts, tv = colorsys.rgb_to_hsv(*(np.asarray(rgb, float) / 255.0))
    th *= 360.0
    a, b, c = np.indices(bins)
    hc, sc, vc = (a + .5) / bins[0] * 360, (b + .5) / bins[1], (c + .5) / bins[2]
    dh = np.abs(hc - th)
    dh = np.minimum(dh, 360 - dh)
    e = ((vc - tv) / sigma[2]) ** 2
    if tv >= 0.15:                      # quá tối thì bỏ qua sắc độ và độ bão hòa
        e = e + ((sc - ts) / sigma[1]) ** 2
        if ts >= 0.15:                  # gần vô sắc thì bỏ qua hue
            e = e + (dh / sigma[0]) ** 2
    return H @ np.exp(-0.5 * e).ravel()


def zscore(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / (x.std() + 1e-12)


def hybrid_scores(sim_text, coverage, lam):
    """Điểm lai = (1-λ)·z(văn bản) + λ·z(màu). Cao = tốt."""
    return (1 - lam) * zscore(sim_text) + lam * zscore(coverage)


def compose(e_img, e_txt, alpha):
    """Truy vấn ảnh + văn bản trong không gian CLIP: chuẩn hóa(e_img + α·e_txt)."""
    v = e_img + alpha * e_txt
    return v / (np.linalg.norm(v) + 1e-12)
