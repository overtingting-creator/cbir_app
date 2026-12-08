"""Đối chiếu bản tự cài đặt với OpenCV / NumPy và các kiểm tra tính đúng đắn."""
import numpy as np
import cv2
from .colorspace import rgb_to_hsv, rgb_to_gray
from .features import sobel, rgb_hist, hsv_hist, edge_orient_hist
from . import distances as Dm
from .texture import lbp_hist
from .bovw import kmeans, dense_sift, encode
from .fusion import fusion_weights, BLOCKS


def _row(name, err, tol, note=""):
    return {"Kiểm tra": name, "Sai số lớn nhất": float(err), "Ngưỡng": tol, "Kết quả": "ĐẠT" if err <= tol else "KHÔNG ĐẠT", "Ghi chú": note}


def run_all(images, n_samples=10, seed=0):
    rng = np.random.default_rng(seed)
    sel = rng.choice(len(images), size=min(n_samples, len(images)), replace=False)
    rows = []

    e_hsv = e_gray = e_sob = e_hist = 0
    for i in sel:
        im = images[i]
        ref = cv2.cvtColor(im.astype(np.float32) / 255.0, cv2.COLOR_RGB2HSV)
        mine = rgb_to_hsv(im)
        dh = np.abs(mine[..., 0] - ref[..., 0])
        dh = np.minimum(dh, 360 - dh)
        e_hsv = max(e_hsv, dh.max() / 360, np.abs(mine[..., 1:] - ref[..., 1:]).max())
        g = rgb_to_gray(im)
        e_gray = max(e_gray, np.abs(g - cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(float)).max())
        mag, _, gx, gy = sobel(g)
        rgx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
        rgy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
        e_sob = max(e_sob, np.abs(gx - rgx).max(), np.abs(gy - rgy).max())
        h = rgb_hist(im, (8, 8, 8))
        ref_h = np.histogramdd(im.reshape(-1, 3), bins=(np.linspace(0, 256, 9),) * 3)[0].ravel()
        e_hist = max(e_hist, np.abs(h - ref_h / ref_h.sum()).max())
    rows += [
        _row("RGB→HSV so với cv2.cvtColor (sai số tương đối)", e_hsv, 1e-2, "H đo theo vòng tròn 360°"),
        _row("RGB→Gray so với cv2 (mức xám)", e_gray, 1.0, "cv2 làm tròn về số nguyên"),
        _row("Sobel Gx, Gy so với cv2.Sobel", e_sob, 1e-6),
        _row("Histogram RGB 8x8x8 so với np.histogramdd", e_hist, 1e-12),
    ]

    # Độ đo so với cv2.compareHist
    a = hsv_hist(images[sel[0]]).astype(np.float32)
    b = hsv_hist(images[sel[-1]] if len(sel) > 1 else images[sel[0]]).astype(np.float32)
    A, B = a.astype(float), b.astype(float)
    X = B[None, :]
    rows += [
        _row("Chi-square so với cv2 (CHISQR_ALT / 4)", abs(Dm.chi_square(A, X)[0] - cv2.compareHist(a, b, cv2.HISTCMP_CHISQR_ALT) / 4), 1e-5),
        _row("Giao histogram so với cv2 (1 − INTERSECT)", abs(Dm.intersection(A, X)[0] - (1 - cv2.compareHist(a, b, cv2.HISTCMP_INTERSECT))), 1e-5),
        _row("Bhattacharyya so với cv2", abs(Dm.bhattacharyya(A, X)[0] - cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA)), 1e-4),
    ]

    # Kiểm tra tính chất
    flat = np.full((32, 32, 3), (200, 30, 30), np.uint8)
    h = hsv_hist(flat)
    rows.append(_row("Ảnh một màu → histogram chỉ có 1 bin khác 0", abs((h > 0).sum() - 1), 0))
    rows.append(_row("Tổng histogram = 1 (chuẩn hóa L1)", abs(h.sum() - 1), 1e-12))
    v = hsv_hist(images[sel[0]])
    rows.append(_row("Khoảng cách của vector với chính nó = 0 (mọi độ đo)",
                     max(abs(f(v, v[None, :])[0]) for f in Dm.DISTANCES.values()), 1e-6))
    im = images[sel[0]]
    rows.append(_row("Xoay ảnh 90° → histogram màu không đổi", np.abs(hsv_hist(im) - hsv_hist(np.rot90(im))).max(), 1e-12))
    rows.append(_row("Histogram hướng biên được chuẩn hóa (tổng = 1)",
                     abs(edge_orient_hist(im)[:-1].sum() - 1) if edge_orient_hist(im)[:-1].sum() > 0 else 0, 1e-9))

    # --- kết cấu, BoVW, kết hợp ---
    g = rgb_to_gray(images[sel[0]])
    rows.append(_row("LBP: ảnh phẳng → 1 bin; tổng histogram = 1",
                     abs((lbp_hist(np.full((16, 16), 90.0)) > 0).sum() - 1) + abs(lbp_hist(g).sum() - 1), 1e-12))
    rows.append(_row("LBP bất biến khi cộng hằng số độ sáng", np.abs(lbp_hist(g) - lbp_hist(g + 40.0)).max(), 1e-12,
                     "so sánh theo thứ tự cường độ"))
    rows.append(_row("LBP bất biến khi nhân hệ số dương", np.abs(lbp_hist(g) - lbp_hist(g * 1.5)).max(), 1e-12))
    centers = np.array([[0, 0], [10, 10], [-10, 8]], float)
    Xk = np.concatenate([c + rng.normal(0, .3, (150, 2)) for c in centers])
    C = kmeans(Xk, 3)
    rows.append(_row("K-Means khôi phục 3 tâm đã biết (sai số vị trí)",
                     max(min(np.linalg.norm(c - cc) for cc in C) for c in centers), 0.2))
    d = dense_sift(images[sel[0]])
    Cv = kmeans(d, 8, iters=5)
    rows.append(_row("BoVW: histogram từ vựng tổng = 1", abs(encode(d, Cv).sum() - 1), 1e-12))
    worst = 0.0
    for ws_, wd_, wt_, wb_ in [(0.3, 0.0, 0.0, 0.0), (0.3, 0.5, 0.2, 0.2), (1, 1, 0, 0), (0, 0, 0.7, 0.7)]:
        worst = max(worst, abs(sum(fusion_weights(BLOCKS, ws_, wd_, wt_, wb_).values()) - 1))
    rows.append(_row("Kết hợp: tổng trọng số các khối = 1", worst, 1e-12))
    return rows
