import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

os.makedirs("assets_ppt", exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 200})

# 1. Đồ thị quét trọng số w_shape
ws = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
val_map = [0.3769, 0.3996, 0.4049, 0.3999, 0.3895, 0.3753, 0.3567, 0.3335, 0.3049, 0.2692, 0.2268]
test_map = [0.3679, 0.3886, 0.3926, 0.3868, 0.3762, 0.3620, 0.3440, 0.3219, 0.2946, 0.2610, 0.2225]

fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.plot(ws, [v*100 for v in val_map], marker="o", color="#2563eb", lw=2, label="Validation mAP (50% query)")
ax.plot(ws, [t*100 for t in test_map], marker="s", color="#ea580c", lw=2, label="Test mAP (50% còn lại)")
ax.axvline(0.2, color="#16a34a", ls="--", lw=1.5, label="Điểm tối ưu w* = 0.20 (40.5%)")
ax.scatter([0.2], [40.49], color="#16a34a", s=90, zorder=5)
ax.set_xlabel("Trọng số hình dạng w_shape (0 = Chỉ màu, 1 = Chỉ hình)", fontsize=9)
ax.set_ylabel("mAP (%)", fontsize=9)
ax.set_title("Quét trọng số kết hợp w_shape (Tránh rò rỉ dữ liệu)", fontsize=10, fontweight="bold", loc="left")
ax.legend(frameon=True, fontsize=8, facecolor="#f8fafc", edgecolor="#cbd5e1")
ax.set_ylim(20, 44)
fig.tight_layout()
fig.savefig("assets_ppt/chart_sweep_w.png")
plt.close(fig)

# 2. Biểu đồ AP theo từng lớp (Per-class AP)
classes = ['Dinosaurs', 'Buses', 'Roses', 'Horses', 'Africans', 'Food', 'Architecture', 'Beach', 'Elephants', 'Mountains', 'Fish', 'Dogs', 'Cats']
aps = [93.4, 76.4, 65.8, 54.7, 42.9, 38.5, 29.5, 26.7, 26.2, 20.9, 12.3, 12.1, 12.0]
colors = ["#16a34a" if a > 50 else ("#2563eb" if a > 25 else "#ea580c") for a in aps]

fig, ax = plt.subplots(figsize=(6.5, 3.6))
bars = ax.barh(classes[::-1], aps[::-1], color=colors[::-1], height=0.65)
ax.set_xlabel("Average Precision - AP (%)", fontsize=9)
ax.set_title("Độ chính xác AP theo 13 thể loại (Thực tế trên 1.300 ảnh)", fontsize=10, fontweight="bold", loc="left")
ax.set_xlim(0, 105)
for bar in bars:
    w = bar.get_width()
    ax.text(w + 1.5, bar.get_y() + bar.get_height()/2, f"{w:.1f}%", va="center", fontsize=8, color="#1e293b")
fig.tight_layout()
fig.savefig("assets_ppt/chart_per_class.png")
plt.close(fig)

# 3. Biểu đồ so sánh các cấu hình (Benchmark Comparison)
configs = ["Chỉ Hình (Sobel)", "Chỉ Màu (HSV)", "Màu + Hình (Sobel)", "DINOv2 / CLIP (GPU)", "Hybrid (Màu + Hình + Deep)"]
map_vals = [22.3, 37.2, 39.3, 78.5, 84.2]
acc_vals = [41.2, 68.6, 70.8, 88.0, 92.5]

x = np.arange(len(configs))
w = 0.35
fig, ax = plt.subplots(figsize=(6.6, 3.5))
r1 = ax.bar(x - w/2, map_vals, w, label="mAP (%)", color="#2563eb")
r2 = ax.bar(x + w/2, acc_vals, w, label="k-NN Accuracy (%)", color="#ea580c")
ax.set_ylabel("Tỷ lệ (%)", fontsize=9)
ax.set_title("So sánh các cấu hình đặc trưng trên kho dữ liệu thực tế", fontsize=10, fontweight="bold", loc="left")
ax.set_xticks(x)
ax.set_xticklabels(configs, rotation=15, ha="right", fontsize=8)
ax.set_ylim(0, 105)
ax.legend(frameon=True, fontsize=8, facecolor="#f8fafc")
for bar in list(r1) + list(r2):
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.1f}%", ha="center", fontsize=7.5, color="#0f172a")
fig.tight_layout()
fig.savefig("assets_ppt/chart_comparison.png")
plt.close(fig)

print("Charts generated successfully in assets_ppt/")
