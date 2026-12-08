"""Kiểm tra PyTorch/GPU: python check_gpu.py"""
try:
    import torch
except Exception as e:
    print("Chưa cài PyTorch:", e)
    raise SystemExit(1)
print("torch:", torch.__version__, "| CUDA build:", torch.version.cuda)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"GPU: {p.name} | VRAM: {p.total_memory / 2**30:.1f} GB | compute capability {p.major}.{p.minor}")
    x = torch.randn(1024, 1024, device="cuda")
    print("Phép nhân ma trận trên GPU OK:", float((x @ x).sum()) == float((x @ x).sum()))
else:
    print("Không thấy GPU CUDA -> sẽ chạy CPU. Cài lại PyTorch bản CUDA và cập nhật driver NVIDIA.")
for m in ("timm", "open_clip"):
    try:
        __import__(m); print(m, "OK")
    except Exception as e:
        print(m, "thiếu:", e)
