"""Đặc trưng kết cấu: LBP đồng dạng (uniform LBP, P=8, R=1) tự cài đặt bằng numpy."""
import numpy as np
from .colorspace import rgb_to_gray


def _uniform_lut():
    """Bảng ánh xạ 256 mã LBP -> 59 nhãn: 58 mẫu đồng dạng (<= 2 lần chuyển 0/1 theo vòng) + 1 nhãn 'khác'."""
    lut = np.zeros(256, np.int32)
    nxt = 0
    for code in range(256):
        bits = [(code >> i) & 1 for i in range(8)]
        trans = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        if trans <= 2:
            lut[code] = nxt
            nxt += 1
        else:
            lut[code] = -1
    lut[lut < 0] = nxt          # nxt == 58
    return lut


LUT = _uniform_lut()
N_LABELS = 59


def lbp_codes(gray):
    """Mã LBP 8 bit cho từng pixel: bit i = 1 nếu láng giềng i >= pixel giữa (đi theo chiều kim đồng hồ từ góc trên trái)."""
    p = np.pad(gray, 1, mode="edge")
    c = p[1:-1, 1:-1]
    H, W = c.shape
    nb = [p[0:H, 0:W], p[0:H, 1:W + 1], p[0:H, 2:W + 2], p[1:H + 1, 2:W + 2],
          p[2:H + 2, 2:W + 2], p[2:H + 2, 1:W + 1], p[2:H + 2, 0:W], p[1:H + 1, 0:W]]
    code = np.zeros(c.shape, np.int32)
    for i, n in enumerate(nb):
        code |= (n >= c).astype(np.int32) << i
    return code


def lbp_hist(gray, grid=1):
    """Histogram LBP đồng dạng (59 bin), chia lưới grid x grid khối rồi nối lại; chuẩn hóa L1."""
    codes = LUT[lbp_codes(gray)]
    H, W = codes.shape
    out = []
    for i in range(grid):
        for j in range(grid):
            blk = codes[i * H // grid:(i + 1) * H // grid, j * W // grid:(j + 1) * W // grid]
            h = np.bincount(blk.ravel(), minlength=N_LABELS).astype(np.float64)
            out.append(h / max(h.sum(), 1.0))
    return np.concatenate(out) / grid ** 2


def extract_texture(rgb, cfg):
    return lbp_hist(rgb_to_gray(rgb), cfg.get("texture_grid", 1))
