# CBIR – Tìm kiếm ảnh tương tự bằng histogram màu + k-NN (Đề tài 38)

Chạy local, giao diện Streamlit.

## Cài đặt & chạy
```
pip install -r requirements.txt
streamlit run app.py        # hoặc run.bat (Windows) / ./run.sh
```
Trình duyệt mở tại http://localhost:8501. Lần đầu bấm **Tạo dữ liệu demo** (6 lớp ảnh tổng hợp) để thử,
sau đó trỏ **Thư mục ảnh** tới bộ thật (Corel-1k: `0.jpg … 999.jpg`, hoặc thư mục con = lớp).

## Cấu trúc
```
app.py                giao diện 6 tab (Dữ liệu · Đặc trưng · Truy vấn · Đánh giá · Thí nghiệm · Kiểm chứng)
core/colorspace.py    RGB→HSV, gray (tự cài)
core/features.py      histogram RGB/HSV, lưới, color moments, Sobel, histogram hướng biên (tự cài)
core/distances.py     Euclidean, Manhattan, Chi-square, Giao histogram, Bhattacharyya, Cosine, Mahalanobis
core/retrieval.py     Index, xếp hạng top-k, bỏ phiếu k-NN, Rocchio (relevance feedback)
core/evaluate.py      P@k, R@k, AP/mAP, PR, confusion matrix
core/experiments.py   7 thí nghiệm → DataFrame/CSV
core/transforms.py    sáng, tương phản, nhiễu, xoay, co giãn, làm mờ
core/verify.py        đối chiếu với OpenCV/NumPy + kiểm tra tính chất
core/fusion.py        trọng số kết hợp 5 khối (màu, hình, kết cấu, BoVW, học sâu), tương thích ngược
core/texture.py       LBP đồng dạng (tự cài)
core/bovw.py          Bag of Visual Words: SIFT dày (RootSIFT) + K-Means tự cài + histogram từ vựng
core/learnw.py        học trọng số: quét lưới và hồi quy logistic w>=0 (tự cài)
core/explain.py       giải thích kết quả (đóng góp từng khối, bin màu chung/khác)
core/hybrid.py        tìm kiếm lai: văn bản + màu, ảnh mẫu + văn bản
tools/prepare_dataset.py  xuất Oxford Flowers / Caltech-101 thành thư mục theo lớp
core/deep.py          (mở rộng) đặc trưng học sâu: DINOv2, CLIP, ResNet-50 — chỉ trích vector, import PyTorch lười
check_gpu.py          kiểm tra PyTorch/GPU
tests/                pytest
```
Chạy test: `python -m pytest tests`. Đặc trưng được cache vào `cache/*.npy` (xóa thư mục này nếu muốn tính lại).

## Gợi ý dùng cho báo cáo
- Tab **Thí nghiệm** xuất CSV cho từng bảng ở chương 3; tab **Kiểm chứng** là bằng chứng cài đặt đúng.
- Thí nghiệm 4 chọn trọng số hình dạng trên validation và báo cáo trên test (tránh rò rỉ).
- Dữ liệu demo là ảnh tổng hợp, kết quả cao bất thường; hãy đo trên Corel-1k hoặc bộ ảnh thật cho báo cáo.

## Phần mở rộng: đặc trưng học sâu (tùy chọn)
Phần cổ điển chạy độc lập, **không cần PyTorch**. Muốn dùng tab **🚀 Mở rộng** và mục "5 · Học sâu" ở thanh bên:

1. Vào https://pytorch.org → *Get Started* → chọn **Stable · Windows · Pip · Python · CUDA** (card Quadro T2000 dùng được các bản CUDA 12.x; nếu không chắc chọn bản CUDA thấp nhất được liệt kê), chép lệnh `pip install ...` chạy trong cùng môi trường Python với ứng dụng.
2. `pip install -r requirements-deep.txt` (timm, open_clip_torch).
3. `python check_gpu.py` → phải thấy tên GPU. Nếu báo "không thấy GPU", cài lại PyTorch bản CUDA và cập nhật driver NVIDIA; ứng dụng vẫn chạy được bằng CPU nhưng chậm hơn.
4. Lần đầu chọn mô hình, trọng số được tải về (~90–350 MB, cần Internet), đặc trưng được cache vào `cache/*.npy`.

Gợi ý: nạp dữ liệu với kích thước chuẩn hóa **224** khi dùng học sâu; 4 GB VRAM đủ cho batch 32 (tự giảm nếu hết VRAM).

Nội dung tab Mở rộng: (A) so sánh cổ điển / học sâu / kết hợp và quét trọng số; (B) query expansion (không cần PyTorch);
(C) tìm ảnh bằng câu mô tả và phân loại zero-shot với CLIP.
Học sâu chỉ đóng vai trò **mốc so sánh**; phần được chấm theo đề vẫn là histogram + k-NN tự cài đặt.

## Nâng cấp: kết cấu, BoVW, học trọng số, giải thích, tìm kiếm lai, bộ dữ liệu thứ hai
- **Thanh bên, mục 6:** bật *Kết cấu (LBP)* và *Bag of Visual Words*. Lần đầu bật BoVW sẽ xây từ vựng bằng K-Means (cache trong `cache/`).
- **Tab Đặc trưng:** thêm ảnh nhãn LBP, histogram LBP và histogram từ vựng BoVW.
- **Tab Truy vấn:** mục *Giải thích* cho biết khối nào đóng góp bao nhiêu vào khoảng cách, và các bin màu chung / khác nhau nhiều nhất.
- **Thí nghiệm 8:** từng khối và các tổ hợp (ablation). **Thí nghiệm 9:** so sánh chọn tay, quét lưới và hồi quy logistic (học trên 50% truy vấn, báo cáo trên 50% còn lại), có nút áp dụng trọng số học được cho cả ứng dụng. **Thí nghiệm 10:** chạy cùng cấu hình trên bộ ảnh thứ hai.
- **Tab Mở rộng, mục D:** tìm lai *văn bản + màu* và *ảnh mẫu + văn bản* (cần PyTorch + CLIP).
- Bộ ảnh thứ hai: `python tools/prepare_dataset.py flowers102 data/flowers --classes 10 --per-class 100` (cần torchvision và Internet; script này chưa được chạy thử trong môi trường phát triển, nếu tải lỗi hãy tải thủ công và đặt ảnh vào thư mục con theo lớp).
- Lưu ý khi viết báo cáo: từ vựng BoVW được học (không dùng nhãn) trên chính CSDL được đánh giá; trọng số logistic/lưới chỉ học từ nhóm truy vấn train nhưng CSDL xếp hạng vẫn gồm mọi ảnh.
