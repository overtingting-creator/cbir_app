"""Xuất một tập con bộ dữ liệu công khai thành thư mục theo lớp để nạp vào ứng dụng.

Ví dụ:
  python tools/prepare_dataset.py flowers102 data/flowers --classes 10 --per-class 100
  python tools/prepare_dataset.py caltech101  data/caltech --classes 10 --per-class 80

Cần: pip install torchvision (flowers102 cần thêm scipy). Lần đầu sẽ tải bộ dữ liệu (vài trăm MB, cần Internet).
Lưu ý: script này phụ thuộc vào máy chủ tải dữ liệu bên ngoài; nếu tải lỗi, tải thủ công bộ ảnh rồi
tự đặt vào thư mục con theo lớp (mỗi lớp một thư mục).
"""
import argparse
import os
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["flowers102", "caltech101"])
    ap.add_argument("out")
    ap.add_argument("--classes", type=int, default=10)
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--raw", default="data/_raw")
    a = ap.parse_args()
    from torchvision import datasets
    if a.name == "flowers102":
        ds = datasets.Flowers102(a.raw, split="train", download=True)
        ds2 = datasets.Flowers102(a.raw, split="val", download=True)
        items = [(ds[i][0], ds[i][1]) for i in range(len(ds))] + [(ds2[i][0], ds2[i][1]) for i in range(len(ds2))]
        names = None
    else:
        ds = datasets.Caltech101(a.raw, download=True)
        items = [(ds[i][0], ds[i][1]) for i in range(len(ds))]
        names = ds.categories
    by = {}
    for img, y in items:
        by.setdefault(y, []).append(img)
    rng = random.Random(a.seed)
    chosen = [c for c in by if len(by[c]) >= min(a.per_class, 20)]
    rng.shuffle(chosen)
    for c in chosen[:a.classes]:
        d = os.path.join(a.out, f"{names[c] if names else 'class'}_{c:03d}")
        os.makedirs(d, exist_ok=True)
        imgs = by[c][:]
        rng.shuffle(imgs)
        for i, im in enumerate(imgs[:a.per_class]):
            im.convert("RGB").save(os.path.join(d, f"{i:03d}.jpg"), quality=92)
    print("Đã xuất vào", a.out)


if __name__ == "__main__":
    main()
