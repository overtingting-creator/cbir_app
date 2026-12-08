"""Biến đổi ảnh truy vấn để thử độ bền của đặc trưng."""
import numpy as np
import cv2


def brightness(img, delta):
    return np.clip(img.astype(np.float64) + delta, 0, 255).astype(np.uint8)


def contrast(img, factor):
    return np.clip((img.astype(np.float64) - 128) * factor + 128, 0, 255).astype(np.uint8)


def gaussian_noise(img, sigma, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def salt_pepper(img, amount, seed=0):
    rng = np.random.default_rng(seed)
    out = img.copy()
    m = rng.random(img.shape[:2])
    out[m < amount / 2] = 0
    out[m > 1 - amount / 2] = 255
    return out


def rotate(img, angle):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def scale(img, factor):
    h, w = img.shape[:2]
    if factor >= 1:
        ch, cw = int(h / factor), int(w / factor)
        y, x = (h - ch) // 2, (w - cw) // 2
        return cv2.resize(img[y:y + ch, x:x + cw], (w, h), interpolation=cv2.INTER_LINEAR)
    nh, nw = max(int(h * factor), 2), max(int(w * factor), 2)
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    top, left = (h - nh) // 2, (w - nw) // 2
    return cv2.copyMakeBorder(small, top, h - nh - top, left, w - nw - left, cv2.BORDER_REFLECT)


def blur(img, sigma):
    return cv2.GaussianBlur(img, (0, 0), sigma)


# tên hiển thị -> (hàm, tên tham số, các giá trị mặc định khi quét)
TRANSFORMS = {
    "Độ sáng (±)": (brightness, "delta", [-60, -30, 0, 30, 60]),
    "Độ tương phản (×)": (contrast, "hệ số", [0.5, 0.75, 1.0, 1.25, 1.5]),
    "Nhiễu Gaussian": (gaussian_noise, "sigma", [0, 10, 20, 40]),
    "Nhiễu muối tiêu": (salt_pepper, "tỷ lệ", [0, 0.02, 0.05, 0.1]),
    "Xoay (độ)": (rotate, "góc", [0, 10, 20, 45, 90]),
    "Co giãn (×)": (scale, "hệ số", [0.7, 0.85, 1.0, 1.2, 1.5]),
    "Làm mờ Gaussian": (blur, "sigma", [0, 1, 2, 4]),
}
