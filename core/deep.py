"""Đặc trưng học sâu (phần MỞ RỘNG, dùng làm mốc so sánh với đặc trưng cổ điển).

Chỉ trích vector từ mạng đã huấn luyện sẵn (không train). PyTorch được import lười: nếu chưa cài,
phần cổ điển của ứng dụng vẫn chạy bình thường.
"""
import numpy as np

MODELS = {
    "DINOv2 ViT-S/14": dict(kind="timm", name="vit_small_patch14_dinov2.lvd142m", dim=384,
                            note="~90 MB · đặc trưng thị giác thuần, thường rất tốt cho truy hồi ảnh"),
    "CLIP ViT-B/32": dict(kind="clip", name="ViT-B-32", pretrained="openai", dim=512,
                          note="~350 MB · có thêm bộ mã hóa văn bản → tìm ảnh bằng câu mô tả"),
    "ResNet-50 (ImageNet)": dict(kind="timm", name="resnet50.a1_in1k", dim=2048,
                                 note="~100 MB · mốc CNN kinh điển"),
}
INPUT = 224
_LOADED = {}


def available():
    """(True, '') nếu dùng được; ngược lại (False, lý do/hướng dẫn)."""
    try:
        import torch  # noqa: F401
    except Exception:
        return False, "Chưa cài PyTorch. Xem README (mục 'Cài PyTorch') rồi chạy lại ứng dụng."
    missing = []
    for mod, pkg in (("timm", "timm"), ("open_clip", "open_clip_torch")):
        try:
            __import__(mod)
        except Exception:
            missing.append(pkg)
    if missing:
        return False, "Thiếu thư viện: " + ", ".join(missing) + ". Chạy: pip install " + " ".join(missing)
    return True, ""


def device_info():
    try:
        import torch
    except Exception:
        return {"cuda": False, "text": "PyTorch chưa cài"}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        return {"cuda": True, "text": f"GPU: {p.name} · {p.total_memory / 2**30:.1f} GB · torch {torch.__version__}"}
    return {"cuda": False, "text": f"Không thấy GPU CUDA → chạy CPU (chậm hơn) · torch {torch.__version__}"}


class _Model:
    """Bao một mạng: nhận ảnh uint8 (n,H,W,3), trả vector L2-chuẩn hóa (n,D)."""

    def __init__(self, key, device="auto"):
        import torch
        spec = MODELS[key]
        self.torch = torch
        self.key, self.spec = key, spec
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.tokenizer = None
        if spec["kind"] == "clip":
            import open_clip
            m, _, _ = open_clip.create_model_and_transforms(spec["name"], pretrained=spec["pretrained"])
            self.tokenizer = open_clip.get_tokenizer(spec["name"])
            self.mean, self.std = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
            self._img = m.encode_image
            self._txt = m.encode_text
        else:
            import timm
            kw = {"img_size": INPUT} if "dinov2" in spec["name"] else {}
            m = timm.create_model(spec["name"], pretrained=True, num_classes=0, **kw)
            cfg = timm.data.resolve_data_config({}, model=m)
            self.mean, self.std = cfg["mean"], cfg["std"]
            self._img, self._txt = m, None
        m.eval().to(self.device)
        self.model = m

    def _prep(self, x):
        t = self.torch
        x = t.from_numpy(x).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        if x.shape[-1] != INPUT:
            x = t.nn.functional.interpolate(x, size=(INPUT, INPUT), mode="bicubic", align_corners=False,
                                            antialias=x.shape[-1] > INPUT).clamp(0, 1)
        mean = t.tensor(self.mean, device=self.device).view(1, 3, 1, 1)
        std = t.tensor(self.std, device=self.device).view(1, 3, 1, 1)
        return (x - mean) / std

    def encode(self, batch):
        t = self.torch
        with t.no_grad(), t.autocast(self.device, dtype=t.float16, enabled=self.device == "cuda"):
            f = self._img(self._prep(batch))
        f = f.float()
        f = f / f.norm(dim=1, keepdim=True).clamp_min(1e-12)
        return f.cpu().numpy().astype(np.float32)

    def encode_text(self, texts):
        if self._txt is None:
            raise ValueError("Mô hình này không có bộ mã hóa văn bản (dùng CLIP).")
        t = self.torch
        with t.no_grad():
            f = self._txt(self.tokenizer(list(texts)).to(self.device)).float()
        f = f / f.norm(dim=1, keepdim=True).clamp_min(1e-12)
        return f.cpu().numpy().astype(np.float32)


def get_model(key, device="auto"):
    if key not in _LOADED:
        _LOADED[key] = _Model(key, device)
    return _LOADED[key]


def embed(images, key, batch=32, progress=None):
    """Vector đặc trưng (N,D) float32 cho mảng ảnh uint8 (N,H,W,3). Tự giảm batch nếu hết VRAM."""
    model = get_model(key)
    n, out, i = len(images), [], 0
    while i < n:
        try:
            out.append(model.encode(np.ascontiguousarray(images[i:i + batch])))
            i += batch
            if progress:
                progress(min(i, n) / n)
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and batch > 1:
                model.torch.cuda.empty_cache()
                batch = max(1, batch // 2)
                continue
            raise
    return np.concatenate(out) if out else np.zeros((0, MODELS[key]["dim"]), np.float32)


def embed_text(key, texts):
    return get_model(key).encode_text(texts)
