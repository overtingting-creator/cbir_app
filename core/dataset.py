"""Nạp bộ ảnh (thư mục con = lớp, hoặc Corel-1k phẳng) và sinh dữ liệu demo."""
import os
import hashlib
from dataclasses import dataclass
import numpy as np
from PIL import Image

EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
COREL = ["Châu Phi", "Bãi biển", "Công trình", "Xe buýt", "Khủng long",
         "Voi", "Hoa", "Ngựa", "Núi", "Món ăn"]

COREL_EN = ["African people and villages", "a beach", "buildings", "buses", "dinosaurs",
            "elephants", "flowers", "horses", "mountains and glaciers", "food dishes"]


@dataclass
class Dataset:
    images: np.ndarray      # (N,S,S,3) uint8
    labels: np.ndarray      # (N,)
    paths: list
    class_names: list
    size: int
    key: str

    @property
    def n(self):
        return len(self.labels)

    @property
    def n_classes(self):
        return len(self.class_names)


def _read(path, size):
    im = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def _list_images(d):
    return sorted(f for f in os.listdir(d) if f.lower().endswith(EXT))


def load_folder(root, size=128, max_per_class=None, progress=None):
    root = os.path.abspath(root)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Không tìm thấy thư mục: {root}")
    subs = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    items, names = [], []
    subs = [d for d in subs if _list_images(os.path.join(root, d))]
    if subs:
        names = subs
        for ci, d in enumerate(subs):
            files = _list_images(os.path.join(root, d))[:max_per_class]
            items += [(os.path.join(root, d, f), ci) for f in files]
    else:
        files = _list_images(root)
        stems = [os.path.splitext(f)[0] for f in files]
        if files and all(s.isdigit() for s in stems):          # kiểu Corel-1k: 0.jpg ... 999.jpg
            cls = [int(s) // 100 for s in stems]
            uniq = sorted(set(cls))
            names = [COREL[c] if c < len(COREL) else f"Lớp {c}" for c in uniq]
            cnt = {}
            for f, c in zip(files, cls):
                if max_per_class and cnt.get(c, 0) >= max_per_class:
                    continue
                cnt[c] = cnt.get(c, 0) + 1
                items.append((os.path.join(root, f), uniq.index(c)))
        else:
            raise ValueError("Thư mục cần có các thư mục con (mỗi thư mục là một lớp) "
                             "hoặc ảnh đặt tên số kiểu Corel-1k (0.jpg ... 999.jpg).")
    if not items:
        raise ValueError("Không có ảnh nào trong thư mục.")
    imgs = []
    for i, (p, _) in enumerate(items):
        imgs.append(_read(p, size))
        if progress:
            progress((i + 1) / len(items))
    sig = hashlib.md5((root + str(size) + str(max_per_class) + str(len(items)) +
                       str(sum(int(os.path.getmtime(p)) for p, _ in items[:50]))).encode()).hexdigest()[:12]
    return Dataset(np.stack(imgs), np.array([c for _, c in items]), [p for p, _ in items],
                   names, size, sig)


def make_demo(root, per_class=30, size=128, seed=0):
    """Sinh 6 lớp ảnh tổng hợp (không phải ảnh thật) để chạy thử giao diện."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / size

    def vgrad(top, bot):
        t = yy[..., None]
        return (1 - t) * np.array(top) + t * np.array(bot)

    def jitter(c, a=25):
        return np.clip(np.array(c) + rng.normal(0, a, 3), 0, 255)

    def disc(img, cx, cy, r, col):
        m = (xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2
        img[m] = col

    makers = {}

    def sunset():
        im = vgrad(jitter((250, 120, 40)), jitter((120, 30, 90)))
        disc(im, rng.uniform(.3, .7), rng.uniform(.5, .7), rng.uniform(.08, .15), jitter((255, 230, 120), 10))
        im[yy > .78] = jitter((30, 20, 40), 10)
        return im

    def sea():
        im = vgrad(jitter((150, 200, 245)), jitter((20, 80, 160)))
        im += 12 * np.sin(yy[..., None] * rng.uniform(40, 80) + xx[..., None] * 8)
        return im

    def forest():
        im = vgrad(jitter((60, 120, 50)), jitter((20, 70, 30)))
        for _ in range(rng.integers(8, 16)):
            x = rng.uniform(0, 1)
            im[(np.abs(xx - x) < rng.uniform(.01, .03)) & (yy > rng.uniform(.1, .5))] = jitter((60, 40, 20), 12)
        return im

    def snow():
        im = vgrad(jitter((235, 240, 250), 8), jitter((200, 215, 240), 8))
        im[yy > rng.uniform(.6, .8)] = jitter((250, 250, 255), 4)
        return im

    def desert():
        im = vgrad(jitter((240, 200, 150)), jitter((200, 150, 80)))
        im[yy + .15 * np.sin(xx * rng.uniform(4, 9) + rng.uniform(0, 6)) > .6] = jitter((215, 165, 90), 12)
        return im

    def flowers():
        im = np.ones((size, size, 3)) * jitter((50, 130, 50), 15)
        base = rng.choice([[230, 40, 70], [240, 100, 180], [150, 60, 200], [250, 200, 40]])
        for _ in range(rng.integers(6, 14)):
            disc(im, rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(.05, .1), jitter(base, 20))
        return im

    makers = {"Hoàng hôn": sunset, "Biển": sea, "Rừng": forest, "Tuyết": snow,
              "Sa mạc": desert, "Hoa": flowers}
    for name, fn in makers.items():
        d = os.path.join(root, name)
        os.makedirs(d, exist_ok=True)
        for i in range(per_class):
            im = fn() + rng.normal(0, 6, (size, size, 3))
            Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(os.path.join(d, f"{i:03d}.jpg"), quality=92)
    return root
