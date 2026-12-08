"""Tính và cache đặc trưng (RAM + file .npy) để đổi tham số không phải trích lại toàn bộ."""
import os
import json
import hashlib
import numpy as np
from .features import extract_color, extract_shape
from .texture import extract_texture
from . import deep as _deep
from . import bovw as _bovw

_MEM = {}
COLOR_KEYS = ("space", "bins", "color_mode", "grid")
SHAPE_KEYS = ("edge_bins", "edge_thresh")
TEXTURE_KEYS = ("texture_grid",)


def _h(obj):
    return hashlib.md5(json.dumps(obj, sort_keys=True, default=list).encode()).hexdigest()[:12]


def compute_blocks(images, cfg, progress=None):
    """Trích đặc trưng trực tiếp (không cache) cho một mảng ảnh (dùng cho ảnh truy vấn)."""
    out = {"color": []}
    if cfg.get("use_shape"):
        out["shape"] = []
    if cfg.get("use_texture"):
        out["texture"] = []
    n = len(images)
    for i, im in enumerate(images):
        out["color"].append(extract_color(im, cfg))
        if "shape" in out:
            out["shape"].append(extract_shape(im, cfg))
        if "texture" in out:
            out["texture"].append(extract_texture(im, cfg))
        if progress and i % 20 == 0:
            progress((i + 1) / n)
    res = {k: np.stack(v) for k, v in out.items()}
    if cfg.get("use_bovw"):
        k_, st_ = cfg.get("bovw_k", 200), cfg.get("bovw_step", 8)
        C = _bovw.load_vocab(cfg["ds_key"], k_, st_)
        res["bovw"] = _bovw.encode_images(images, C, st_)
    if cfg.get("use_deep"):
        res["deep"] = _deep.embed(images, cfg["deep_model"])
    return res


def get_deep(ds, model_key, cache_dir="cache", progress=None):
    """Vector học sâu của cả CSDL (cache RAM + .npy)."""
    slug = "".join(c if c.isalnum() else "_" for c in model_key)
    key = f"{ds.key}_deep_{slug}"
    if key in _MEM:
        return _MEM[key]
    path = os.path.join(cache_dir, key + ".npy")
    if os.path.exists(path):
        arr = np.load(path)
    else:
        arr = _deep.embed(ds.images, model_key, progress=progress)
        os.makedirs(cache_dir, exist_ok=True)
        np.save(path, arr)
    _MEM[key] = arr
    return arr


def get_bovw(ds, k, step, cache_dir="cache", progress=None):
    key = f"{ds.key}_bovw_k{k}_s{step}"
    if key not in _MEM:
        _MEM[key] = _bovw.get_bovw(ds, k, step, cache_dir, progress)
    return _MEM[key]


def _get_block(ds, kind, fn, keys, cfg, cache_dir, progress):
    sub = {k: cfg.get(k) for k in keys}
    key = f"{ds.key}_{kind}_{_h(sub)}"
    if key in _MEM:
        return _MEM[key]
    path = os.path.join(cache_dir, key + ".npy")
    if os.path.exists(path):
        arr = np.load(path)
    else:
        rows = []
        for i, im in enumerate(ds.images):
            rows.append(fn(im, cfg))
            if progress and i % 20 == 0:
                progress((i + 1) / ds.n)
        arr = np.stack(rows)
        os.makedirs(cache_dir, exist_ok=True)
        np.save(path, arr)
    _MEM[key] = arr
    return arr


def get_blocks(ds, cfg, cache_dir="cache", progress=None):
    res = {"color": _get_block(ds, "color", extract_color, COLOR_KEYS, cfg, cache_dir, progress)}
    if cfg.get("use_shape"):
        res["shape"] = _get_block(ds, "shape", extract_shape, SHAPE_KEYS, cfg, cache_dir, progress)
    if cfg.get("use_texture"):
        res["texture"] = _get_block(ds, "texture", extract_texture, TEXTURE_KEYS, cfg, cache_dir, progress)
    if cfg.get("use_bovw"):
        res["bovw"] = get_bovw(ds, cfg.get("bovw_k", 200), cfg.get("bovw_step", 8), cache_dir, progress)
    if cfg.get("use_deep"):
        res["deep"] = get_deep(ds, cfg["deep_model"], cache_dir, progress)
    return res
