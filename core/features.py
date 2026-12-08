"""Trích đặc trưng: màu (RGB/HSV), màu theo khối, color moments, hình dạng (Sobel)."""
import numpy as np
from .colorspace import rgb_to_hsv, rgb_to_gray


def _hist3d(idx_list, bins):
    idx = (idx_list[0] * bins[1] + idx_list[1]) * bins[2] + idx_list[2]
    h = np.bincount(idx.ravel(), minlength=int(np.prod(bins))).astype(np.float64)
    s = h.sum()
    return h / s if s > 0 else h


def _quant(v, n):
    return np.minimum((v * n).astype(int), n - 1)


def rgb_hist(rgb, bins=(8, 8, 8)):
    x = rgb.astype(np.float64) / 256.0
    return _hist3d([_quant(x[..., i], bins[i]) for i in range(3)], bins)


def hsv_hist(rgb, bins=(8, 4, 4)):
    hsv = rgb_to_hsv(rgb)
    h = hsv[..., 0] / 360.0
    return _hist3d([_quant(h, bins[0]), _quant(hsv[..., 1], bins[1]),
                    _quant(hsv[..., 2], bins[2])], bins)


def color_hist(rgb, space="HSV", bins=(8, 4, 4)):
    return hsv_hist(rgb, bins) if space == "HSV" else rgb_hist(rgb, bins)


def grid_hist(rgb, space="HSV", bins=(8, 4, 4), grid=2):
    """Histogram theo lưới grid x grid khối, nối lại (giữ thông tin vị trí)."""
    H, W = rgb.shape[:2]
    out = []
    for i in range(grid):
        for j in range(grid):
            blk = rgb[i * H // grid:(i + 1) * H // grid, j * W // grid:(j + 1) * W // grid]
            out.append(color_hist(blk, space, bins))
    return np.concatenate(out) / grid ** 2


def color_moments(rgb, space="HSV"):
    """Trung bình, độ lệch chuẩn, độ lệch (skewness) của 3 kênh -> 9 chiều."""
    x = rgb_to_hsv(rgb) if space == "HSV" else rgb.astype(np.float64) / 255.0
    x = x.reshape(-1, 3).copy()
    if space == "HSV":
        x[:, 0] /= 360.0
    mu = x.mean(0)
    sd = x.std(0)
    sk = np.cbrt(((x - mu) ** 3).mean(0))
    return np.concatenate([mu, sd, sk])


# ---------- Hình dạng ----------
def _corr2d(img, k):
    """Tương quan 2D 3x3, pad kiểu 'edge'."""
    p = np.pad(img, 1, mode="edge")
    out = np.zeros_like(img)
    for i in range(3):
        for j in range(3):
            out += k[i, j] * p[i:i + img.shape[0], j:j + img.shape[1]]
    return out


KX = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)
KY = KX.T


def sobel(gray):
    gx = _corr2d(gray, KX)
    gy = _corr2d(gray, KY)
    return np.hypot(gx, gy), np.arctan2(gy, gx), gx, gy


def edge_orient_hist(rgb, nbins=12, thresh=40.0):
    """Histogram hướng biên (0..180 độ) có trọng số độ lớn gradient + mật độ biên."""
    mag, ang, _, _ = sobel(rgb_to_gray(rgb))
    mask = mag > thresh
    theta = np.degrees(ang) % 180.0
    idx = np.minimum((theta / 180.0 * nbins).astype(int), nbins - 1)
    h = np.bincount(idx[mask], weights=mag[mask], minlength=nbins).astype(float)
    if h.sum() > 0:
        h /= h.sum()
    density = mask.mean()
    return np.concatenate([h, [density]])


# ---------- Tổ hợp ----------
def extract_color(rgb, cfg):
    space = cfg.get("space", "HSV")
    bins = tuple(cfg.get("bins", (8, 4, 4)))
    mode = cfg.get("color_mode", "global")
    if mode == "grid":
        return grid_hist(rgb, space, bins, cfg.get("grid", 2))
    if mode == "moments":
        return color_moments(rgb, space)
    return color_hist(rgb, space, bins)


def extract_shape(rgb, cfg):
    return edge_orient_hist(rgb, cfg.get("edge_bins", 12), cfg.get("edge_thresh", 40.0))


def extract(rgb, cfg):
    """Trả về dict các khối đặc trưng theo cấu hình cfg."""
    blocks = {"color": extract_color(rgb, cfg)}
    if cfg.get("use_shape", False):
        blocks["shape"] = extract_shape(rgb, cfg)
    return blocks
