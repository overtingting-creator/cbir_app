import os
import sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

def create_deck(filename="bao_cao_cbir.pptx"):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # Color Palette
    DARK_NAVY = RGBColor(15, 34, 64)       # #0f2240
    TECH_BLUE = RGBColor(37, 99, 235)      # #2563eb
    VIBRANT_ORANGE = RGBColor(234, 88, 12) # #ea580c
    EMERALD_GREEN = RGBColor(22, 163, 74)  # #16a34a
    SLATE_TEXT = RGBColor(30, 41, 59)      # #1e293b
    CARD_BG = RGBColor(248, 250, 252)      # #f8fafc
    CARD_BORDER = RGBColor(226, 232, 240)  # #e2e8f0
    WHITE = RGBColor(255, 255, 255)

    def add_header(slide, title_text, category_text="BÁO CÁO ĐỀ TÀI XỬ LÝ ẢNH & THỊ GIÁC MÁY TÍNH"):
        cat_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.5), Inches(0.35))
        tf_cat = cat_box.text_frame
        tf_cat.word_wrap = True
        tf_cat.margin_left = tf_cat.margin_top = tf_cat.margin_right = tf_cat.margin_bottom = 0
        p_cat = tf_cat.paragraphs[0]
        p_cat.text = category_text.upper()
        p_cat.font.size = Pt(11)
        p_cat.font.bold = True
        p_cat.font.color.rgb = TECH_BLUE
        p_cat.font.name = "Arial"

        title_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.72), Inches(11.7), Inches(0.65))
        tf_title = title_box.text_frame
        tf_title.word_wrap = True
        tf_title.margin_left = tf_title.margin_top = tf_title.margin_right = tf_title.margin_bottom = 0
        p_title = tf_title.paragraphs[0]
        p_title.text = title_text
        p_title.font.size = Pt(21)
        p_title.font.bold = True
        p_title.font.color.rgb = DARK_NAVY
        p_title.font.name = "Arial"

        line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.42), Inches(2.2), Inches(0.04))
        line.fill.solid()
        line.fill.fore_color.rgb = TECH_BLUE
        line.line.color.rgb = TECH_BLUE

    def add_card(slide, left, top, width, height, title, items, badge="", accent_color=TECH_BLUE, font_size=10.5):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        card.fill.solid()
        card.fill.fore_color.rgb = CARD_BG
        card.line.color.rgb = CARD_BORDER
        card.line.width = Pt(1.2)

        txBox = slide.shapes.add_textbox(left + Inches(0.22), top + Inches(0.18), width - Inches(0.44), height - Inches(0.36))
        tf = txBox.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

        p_title = tf.paragraphs[0]
        if badge:
            p_title.text = f"[{badge}]  {title}"
        else:
            p_title.text = title
        p_title.font.size = Pt(13)
        p_title.font.bold = True
        p_title.font.color.rgb = accent_color
        p_title.font.name = "Arial"
        p_title.space_after = Pt(8)

        for it in items:
            p = tf.add_paragraph()
            p.text = "•  " + it
            p.font.size = Pt(font_size)
            p.font.color.rgb = SLATE_TEXT
            p.font.name = "Arial"
            p.space_after = Pt(5)

    # -------------------------------------------------------------------------
    # SLIDE 1: TRANG TIÊU ĐỀ
    # -------------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank_layout)
    bg1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
    bg1.fill.solid()
    bg1.fill.fore_color.rgb = DARK_NAVY
    bg1.line.fill.background()

    side_rect = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.2), Inches(0.12), Inches(4.8))
    side_rect.fill.solid()
    side_rect.fill.fore_color.rgb = TECH_BLUE
    side_rect.line.fill.background()

    tb_header = s1.shapes.add_textbox(Inches(1.2), Inches(1.2), Inches(11.0), Inches(0.6))
    tf1 = tb_header.text_frame
    p1 = tf1.paragraphs[0]
    p1.text = "MÔN HỌC: XỬ LÝ ẢNH VÀ THỊ GIÁC MÁY TÍNH (N07)"
    p1.font.size = Pt(14)
    p1.font.bold = True
    p1.font.color.rgb = RGBColor(147, 197, 253)
    p1.font.name = "Arial"

    tb_title = s1.shapes.add_textbox(Inches(1.2), Inches(1.8), Inches(11.0), Inches(2.0))
    tf2 = tb_title.text_frame
    tf2.word_wrap = True
    p2 = tf2.paragraphs[0]
    p2.text = "ĐỀ TÀI 38: TÌM KIẾM ẢNH TƯƠNG TỰ BẰNG HISTOGRAM MÀU VÀ k-NN"
    p2.font.size = Pt(28)
    p2.font.bold = True
    p2.font.color.rgb = WHITE
    p2.font.name = "Arial"
    p2.space_after = Pt(10)

    p2_sub = tf2.add_paragraph()
    p2_sub.text = "Content-Based Image Retrieval (CBIR) · Đa đặc trưng Màu + Biên Sobel · Mở rộng Học sâu trên GPU"
    p2_sub.font.size = Pt(15)
    p2_sub.font.color.rgb = RGBColor(203, 213, 225)
    p2_sub.font.name = "Arial"

    info_card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(1.2), Inches(4.3), Inches(11.0), Inches(1.8))
    info_card.fill.solid()
    info_card.fill.fore_color.rgb = RGBColor(24, 49, 89)
    info_card.line.color.rgb = TECH_BLUE
    info_card.line.width = Pt(1.5)

    tb_info = s1.shapes.add_textbox(Inches(1.5), Inches(4.5), Inches(10.4), Inches(1.4))
    tf_info = tb_info.text_frame
    tf_info.word_wrap = True

    pi1 = tf_info.paragraphs[0]
    pi1.text = "THÔNG TIN THỰC HIỆN:"
    pi1.font.size = Pt(12)
    pi1.font.bold = True
    pi1.font.color.rgb = RGBColor(251, 146, 60)
    pi1.space_after = Pt(6)

    pi2 = tf_info.add_paragraph()
    pi2.text = "• Sinh viên thực hiện:  HOÀNG TRUNG HÙNG   (Mã sinh viên: 20231486)"
    pi2.font.size = Pt(14)
    pi2.font.bold = True
    pi2.font.color.rgb = WHITE
    pi2.space_after = Pt(4)

    pi3 = tf_info.add_paragraph()
    pi3.text = "• Lớp:  DC.CNTT.14.4            |    Giảng viên hướng dẫn:  ThS/TS. ĐẶNG KHÁNH TRUNG"
    pi3.font.size = Pt(13)
    pi3.font.color.rgb = RGBColor(226, 232, 240)

    # -------------------------------------------------------------------------
    # SLIDE 2: ĐẶT VẤN ĐỀ & MỤC TIÊU ĐỀ TÀI
    # -------------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank_layout)
    add_header(s2, "1. Đặt Vấn Đề & Mục Tiêu Nghiên Cứu")

    add_card(s2, Inches(0.8), Inches(1.7), Inches(3.6), Inches(5.3),
             "Hạn chế của Text-based Search",
             ["Tìm kiếm ảnh bằng từ khóa mô tả (Tagging/Metadata) tốn rất nhiều công sức gán nhãn thủ công.",
              "Ngôn ngữ tự nhiên có tính đa nghĩa, chủ quan, không mô tả hết các hoa văn và bố cục phức tạp.",
              "Không thể tìm kiếm khi người dùng có ảnh mẫu sản phẩm thực tế nhưng không biết tên để gõ từ khóa."],
             "THÁCH THỨC", VIBRANT_ORANGE)

    add_card(s2, Inches(4.8), Inches(1.7), Inches(3.6), Inches(5.3),
             "Giải pháp CBIR (Visual Search)",
             ["Tìm kiếm ảnh dựa trên nội dung (Content-Based Image Retrieval - CBIR).",
              "Trích chọn đặc trưng trực tiếp từ tín hiệu ảnh: Màu sắc (Color), Hình dạng biên (Shape/Edge).",
              "Biến ảnh thành vector đặc trưng đa chiều và đo khoảng cách tương đồng hình học.",
              "Ứng dụng cốt lõi của tìm kiếm sản phẩm trên Shopee, Taobao, Pinterest, Google Lens."],
             "GIẢI PHÁP", TECH_BLUE)

    add_card(s2, Inches(8.8), Inches(1.7), Inches(3.6), Inches(5.3),
             "Mục tiêu Đề tài 38",
             ["Tự cài đặt 100% thuật toán từ công thức toán học (HSV, Sobel, 7 độ đo, k-NN, Rocchio, mAP).",
              "Kết hợp đa đặc trưng Màu + Biên dạng với chuẩn hóa thang đo khoảng cách (Scale Normalization).",
              "Đo đạc khoa học bằng Leave-One-Out trên 1.300 ảnh thực tế và mở rộng Deep Learning trên GPU."],
             "MỤC TIÊU", EMERALD_GREEN)

    # -------------------------------------------------------------------------
    # SLIDE 3: KIẾN TRÚC TỔNG THỂ HỆ THỐNG
    # -------------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank_layout)
    add_header(s3, "2. Kiến Trúc Tổng Thể Hệ Thống CBIR")

    steps = [
        ("BƯỚC 1: TIỀN XỬ LÝ", Inches(0.8), Inches(1.7), Inches(2.7), Inches(5.3),
         ["Đọc ảnh số từ CSDL hoặc tải lên từ người dùng (Upload).",
          "Chuẩn hóa kích thước đồng nhất (64, 128, 224 px).",
          "Hỗ trợ cấu trúc thư mục con = nhãn hoặc tên phẳng Corel-1k."],
         TECH_BLUE),
        ("BƯỚC 2: TRÍCH ĐẶC TRƯNG", Inches(3.8), Inches(1.7), Inches(2.7), Inches(5.3),
         ["Màu sắc: RGB/HSV 3D Histogram, Lưới Grid 2x2, Color Moments.",
          "Hình dạng: Nhân chập Sobel, biên độ |G|, Histogram hướng biên (EOH).",
          "Học sâu: DINOv2, CLIP, ResNet trích xuất vector ngữ nghĩa."],
         VIBRANT_ORANGE),
        ("BƯỚC 3: LẬP CHỈ MỤC & ĐO ĐẠC", Inches(6.8), Inches(1.7), Inches(2.7), Inches(5.3),
         ["Cơ chế cache 2 tầng: RAM và file .npy theo hash MD5 cấu hình.",
          "Chuẩn hóa khoảng cách trung bình (Scale Normalization).",
          "Kết hợp đa đặc trưng: d = wc·d_màu + ws·d_hình + wd·d_sâu."],
         DARK_NAVY),
        ("BƯỚC 4: XẾP HẠNG & PHẢN HỒI", Inches(9.8), Inches(1.7), Inches(2.7), Inches(5.3),
         ["Xếp hạng Top-k theo khoảng cách nhỏ nhất (tương đồng cao nhất).",
          "Phân lớp k-NN (bỏ phiếu đa số hoặc có trọng số 1/d).",
          "Phản hồi liên quan Rocchio: cập nhật vector theo đánh giá 👍/👎."],
         EMERALD_GREEN)
    ]
    for b_title, b_l, b_t, b_w, b_h, b_items, b_col in steps:
        add_card(s3, b_l, b_t, b_w, b_h, b_title, b_items, "", b_col)

    # -------------------------------------------------------------------------
    # SLIDE 4: TRÍCH XUẤT ĐẶC TRƯNG MÀU SẮC
    # -------------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank_layout)
    add_header(s4, "3. Trích Xuất Đặc Trưng Màu Sắc (Color Features)")

    add_card(s4, Inches(0.8), Inches(1.7), Inches(5.6), Inches(2.5),
             "Tại sao chọn Không gian màu HSV thay vì RGB?",
             ["Không gian RGB trộn lẫn độ sáng (Luminance) và sắc độ màu (Chrominance), nhạy cảm với ánh sáng.",
              "Không gian HSV tách biệt: H (Sắc độ 0-360°), S (Độ bão hòa 0-1), V (Độ sáng 0-1).",
              "Tự cài đặt thuật toán rgb_to_hsv vector hóa toàn phần bằng NumPy, đạt sai số < 1e-4 so với OpenCV."],
             "KHÔNG GIAN MÀU", TECH_BLUE)

    add_card(s4, Inches(6.8), Inches(1.7), Inches(5.6), Inches(2.5),
             "Global 3D Color Histogram (Histogram Toàn Cục)",
             ["Lượng tử hóa các kênh màu thành nH x nS x nV bin (mặc định HSV 8x4x4 = 128 chiều, RGB 8x8x8 = 512 chiều).",
              "Sử dụng kỹ thuật ánh xạ chỉ số phẳng: idx = (H·nS + S)·nV + V và np.bincount.",
              "Chuẩn hóa vector theo chuẩn L1 (tổng tần số = 1) giúp bất biến với độ phân giải và kích thước ảnh."],
             "HISTOGRAM 3D", VIBRANT_ORANGE)

    add_card(s4, Inches(0.8), Inches(4.5), Inches(5.6), Inches(2.5),
             "Grid Color Histogram (Histogram Theo Khối Lưới)",
             ["Khắc phục nhược điểm mất thông tin vị trí không gian của histogram toàn cục.",
              "Chia ảnh thành lưới n x n khối (ví dụ 2x2 = 4 khối, 3x3 = 9 khối).",
              "Trích histogram độc lập cho từng khối và nối lại (concatenate), bảo toàn vị trí các vùng màu cục bộ."],
             "KHÔNG GIAN KHỐI", EMERALD_GREEN)

    add_card(s4, Inches(6.8), Inches(4.5), Inches(5.6), Inches(2.5),
             "Color Moments (Mô-men Thống Kê Màu)",
             ["Nén cực gọn phân bố màu thành 9 chiều: 3 kênh màu x 3 mô-men thống kê.",
              "Bao gồm: Trung bình (Mean - μ), Độ lệch chuẩn (Std - σ), và Độ xiên lệch (Skewness = cbrt(E[(X-μ)³])).",
              "Tự động chuẩn hóa z-score trước khi đo khoảng cách Euclidean, tốc độ tính toán siêu nhanh."],
             "COLOR MOMENTS", DARK_NAVY)

    # -------------------------------------------------------------------------
    # SLIDE 5: TRÍCH XUẤT ĐẶC TRƯNG HÌNH DẠNG (SOBEL)
    # -------------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank_layout)
    add_header(s5, "4. Trích Xuất Đặc Trưng Hình Dạng (Shape / Edge Features)")

    add_card(s5, Inches(0.8), Inches(1.7), Inches(5.6), Inches(5.3),
             "Toán tử Sobel & Đạo hàm Không gian 2D",
             ["Chuyển ảnh sang mức xám: Y = 0.299·R + 0.587·G + 0.114·B.",
              "Tự cài đặt tích chập 2D (_corr2d) với hai nhân đạo hàm Sobel 3x3:",
              "   Kx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]  (đạo hàm ngang)",
              "   Ky = [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]   (đạo hàm dọc)",
              "Biên độ Gradient: |G| = sqrt(Gx² + Gy²).",
              "Hướng góc Gradient: θ = arctan(Gy / Gx) mod 180°.",
              "Đối chiếu cv2.Sobel: sai số lớn nhất đạt mức siêu nhỏ 2.27e-13."],
             "TOÁN HỌC SOBEL", TECH_BLUE)

    add_card(s5, Inches(6.8), Inches(1.7), Inches(5.6), Inches(5.3),
             "Edge Orientation Histogram (EOH) & Mật độ biên",
             ["Lọc pixel biên có ý nghĩa: chỉ chọn pixel có độ lớn gradient |G| > Threshold (ngưỡng mặc định 40.0).",
              "Chia khoảng góc 0° - 180° thành n bin (mặc định 12 bin, mỗi bin 15°).",
              "Tích lũy có trọng số: mỗi pixel biên đóng góp một lượng đúng bằng độ lớn |G| vào bin hướng góc θ tương ứng.",
              "Chuẩn hóa L1 cho histogram hướng biên.",
              "Bổ sung 1 chiều đặc trưng mật độ biên (Edge Density = số pixel biên / tổng số pixel).",
              "Tổng vector hình dạng = 13 chiều (12 bin hướng + 1 mật độ)."],
             "HISTOGRAM HƯỚNG BIÊN", VIBRANT_ORANGE)

    # -------------------------------------------------------------------------
    # SLIDE 6: KẾT QUẢ KIỂM CHỨNG TOÁN HỌC VỚI OPENCV
    # -------------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank_layout)
    add_header(s6, "5. Kết Quả Kiểm Chứng Tính Đúng Đắn Với OpenCV / NumPy", "KẾT QUẢ KIỂM CHỨNG THỰC TẾ (TAB 6)")

    add_card(s6, Inches(0.8), Inches(1.7), Inches(5.6), Inches(5.3),
             "Bảng Đối Chiếu Sai Số Thực Tế (12/12 ĐẠT)",
             ["Kiểm chứng tự động trên ảnh ngẫu nhiên bằng core/verify.py:",
              "• Chuyển đổi RGB→HSV so với cv2.cvtColor: Sai số = 3.04e-05  [✅ ĐẠT]",
              "• Mức xám RGB→Gray so với cv2: Sai số = 0.50 (làm tròn số nguyên)  [✅ ĐẠT]",
              "• Đạo hàm Sobel Gx, Gy so với cv2.Sobel: Sai số = 2.27e-13  [✅ ĐẠT]",
              "• Histogram RGB 8x8x8 so với np.histogramdd: Sai số = 0.00e+00  [✅ ĐẠT]",
              "• Chi-square so với cv2.compareHist: Sai số = 2.86e-09  [✅ ĐẠT]",
              "• Giao histogram (1 - INTERSECT) so với cv2: Sai số = 0.00e+00  [✅ ĐẠT]",
              "• Bhattacharyya so với cv2.compareHist: Sai số = 2.22e-16  [✅ ĐẠT]"],
             "ĐỐI CHIẾU THƯ VIỆN", TECH_BLUE, font_size=10.0)

    add_card(s6, Inches(6.8), Inches(1.7), Inches(5.6), Inches(5.3),
             "Kiểm Tra Các Tính Chất Toán Học Bắt Buộc",
             ["• Ảnh một màu thuần nhất: Histogram chỉ có duy nhất 1 bin > 0 [✅ ĐẠT]",
              "• Tổng phân bố xác suất: sum(h) = 1.0 (Chuẩn hóa L1 tuyệt đối) [✅ ĐẠT]",
              "• Tính phản xạ: Khoảng cách vector với chính nó d(v, v) = 0 (mọi độ đo) [✅ ĐẠT]",
              "• Tính bất biến hình học: Xoay ảnh 90° -> Histogram màu không đổi (sai số = 0.00) [✅ ĐẠT]",
              "• Chuẩn hóa vector hướng biên Sobel: sum(EOH) = 1.0 [✅ ĐẠT]",
              "",
              "Ý nghĩa khoa học:",
              "Chứng minh toàn bộ thuật toán tự viết bằng NumPy hoạt động chính xác tuyệt đối theo chuẩn mực toán học quốc tế."],
             "TÍNH CHẤT TOÁN HỌC", EMERALD_GREEN, font_size=10.0)

    # -------------------------------------------------------------------------
    # SLIDE 7: ĐỘ ĐO & CHUẨN HÓA THANG ĐO KHOẢNG CÁCH
    # -------------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank_layout)
    add_header(s7, "6. Độ Đo Khoảng Cách & Chuẩn Hóa Thang Đo (Scale Normalization)")

    add_card(s7, Inches(0.8), Inches(1.7), Inches(5.6), Inches(5.3),
             "Hệ thống 7 Độ đo Khoảng cách Vector",
             ["Chi-square (Mặc định tối ưu cho Histogram): d = 0.5 · Σ (p - q)² / (p + q + ε).",
              "Giao Histogram (Histogram Intersection): d = 1 - Σ min(p, q) / Σ q.",
              "Bhattacharyya: Đo độ chồng chập phân bố xác suất: d = sqrt(1 - Σ sqrt(p·q)).",
              "Manhattan (L1 norm): d = Σ |p - q|.",
              "Euclidean (L2 norm): d = sqrt(Σ (p - q)²).",
              "Cosine Distance: d = 1 - (p·q) / (||p|| · ||q||).",
              "Mahalanobis: Đo tương quan thống kê ma trận hiệp phương sai CSDL (có làm trắng Whitening)."],
             "7 ĐỘ ĐO", TECH_BLUE)

    add_card(s7, Inches(6.8), Inches(1.7), Inches(5.6), Inches(5.3),
             "Kỹ thuật Chuẩn hóa Thang đo (Scale Normalization)",
             ["Vấn đề: Khoảng cách màu d_color và khoảng cách hình dạng d_shape có miền giá trị và phương sai hoàn toàn khác nhau.",
              "Nếu cộng trực tiếp, đặc trưng có biên độ lớn hơn sẽ chiếm ưu thế tuyệt đối.",
              "Giải pháp (Index.scale):",
              "   • Lấy mẫu ngẫu nhiên các cặp ảnh trong CSDL.",
              "   • Tính khoảng cách trung bình làm hệ số chuẩn hóa: d_tilde = d / d_mean_CSDL.",
              "Kết hợp tuyến tính đa đặc trưng:",
              "   d_tổng = (1 - w_shape)·d_tilde_màu + w_shape·d_tilde_hình.",
              "Đảm bảo đóng góp cân bằng giữa màu sắc và cấu trúc hình dạng."],
             "SCALE NORMALIZATION", EMERALD_GREEN)

    # -------------------------------------------------------------------------
    # SLIDE 8: PHÂN LỚP k-NN & PHẢN HỒI ROCCHIO
    # -------------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank_layout)
    add_header(s8, "7. Phân Lớp k-NN & Phản Hồi Tương Tác Rocchio")

    add_card(s8, Inches(0.8), Inches(1.7), Inches(5.6), Inches(5.3),
             "Phân lớp k-Nearest Neighbors (k-NN)",
             ["Xếp hạng CSDL theo khoảng cách tăng dần với ảnh truy vấn q.",
              "Lấy Top-k láng giềng gần nhất (k tùy chọn từ 1 đến 30, mặc định k = 5).",
              "Cơ chế 1: Bỏ phiếu đa số (Majority Voting) - lớp nào xuất hiện nhiều nhất trong top-k sẽ thắng.",
              "Cơ chế 2: Bỏ phiếu có trọng số (Distance-Weighted Voting):",
              "   Trọng số wi = 1 / (di + ε), láng giềng càng gần càng có tiếng nói quyết định.",
              "Độ tin cậy dự đoán = số phiếu của lớp thắng / tổng số phiếu bầu."],
             "THUẬT TOÁN k-NN", TECH_BLUE)

    add_card(s8, Inches(6.8), Inches(1.7), Inches(5.6), Inches(5.3),
             "Phản hồi Liên quan (Rocchio Relevance Feedback)",
             ["Người dùng duyệt kết quả Top-k và đánh dấu: 👍 (Đúng ý / Liên quan) hoặc 👎 (Sai / Không liên quan).",
              "Công thức dịch chuyển vector truy vấn Rocchio:",
              "   q' = α·q + β·(1/|Rel|)·Σ x - γ·(1/|NonRel|)·Σ y",
              "Ý nghĩa tham số: α = 1.0 (giữ gốc), β = 0.75 (kéo về ảnh đúng), γ = 0.15 (đẩy xa ảnh sai).",
              "Vector mới q' được chiếu về miền không âm và tái chuẩn hóa L1/L2.",
              "Kết quả: Lần tìm kiếm sau đưa các ảnh đúng lên các vị trí đầu tiên."],
             "ROCCHIO FEEDBACK", VIBRANT_ORANGE)

    # -------------------------------------------------------------------------
    # SLIDE 9: KẾT QUẢ THỰC NGHIỆM ĐÁNH GIÁ LEAVE-ONE-OUT
    # -------------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank_layout)
    add_header(s9, "8. Kết Quả Đánh Giá Leave-One-Out & Quét Trọng Số", "KẾT QUẢ THỰC NGHIỆM TRÊN 1.300 ẢNH")

    # Left card with real metrics table
    add_card(s9, Inches(0.8), Inches(1.7), Inches(5.2), Inches(5.3),
             "Số Liệu Đánh Giá Thực Tế (Leave-One-Out)",
             ["Đo đạc toàn diện trên 1.300 ảnh (13 lớp, mỗi ảnh tự loại trừ chính nó):",
              "",
              "• Cấu hình 1: CHỈ MÀU SẮC (HSV 8x4x4, Chi-square):",
              "   - mAP: 37.24%   |   k-NN Acc (k=5): 68.62%",
              "   - P@1: 66.15%   |   P@5: 61.91%   |   P@10: 58.17%",
              "",
              "• Cấu hình 2: MÀU + HÌNH DẠNG SOBEL (w_shape = 0.2 - 0.3):",
              "   - mAP: 39.34%  (+2.10% so với chỉ màu)",
              "   - k-NN Acc: 70.77%  (+2.15% so với chỉ màu)",
              "   - P@1: 70.23%  (+4.08%)",
              "   - P@5: 65.06%  (+3.15%)",
              "   - P@10: 61.18%  (+3.01%)",
              "",
              "Kết luận: Bổ sung biên dạng Sobel cải thiện rõ rệt cả độ chính xác tìm kiếm (mAP) lẫn phân loại (k-NN)."],
             "KẾT QUẢ ĐO ĐẠC", TECH_BLUE, font_size=9.5)

    # Right side: Insert the real generated chart
    chart_sweep_path = os.path.abspath("assets_ppt/chart_sweep_w.png")
    if os.path.exists(chart_sweep_path):
        s9.shapes.add_picture(chart_sweep_path, Inches(6.3), Inches(1.7), width=Inches(6.2))

    card_note = s9.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(6.3), Inches(5.35), Inches(6.2), Inches(1.65))
    card_note.fill.solid()
    card_note.fill.fore_color.rgb = CARD_BG
    card_note.line.color.rgb = CARD_BORDER
    tf_cn = card_note.text_frame
    tf_cn.word_wrap = True
    p_cn = tf_cn.paragraphs[0]
    p_cn.text = "NHẬN XÉT QUAN TRỌNG TỪ THÍ NGHIỆM QUÉT TRỌNG SỐ:"
    p_cn.font.size = Pt(11)
    p_cn.font.bold = True
    p_cn.font.color.rgb = VIBRANT_ORANGE
    p_cn.space_after = Pt(4)
    p_cn2 = tf_cn.add_paragraph()
    p_cn2.text = "• Chia 50% truy vấn làm tập Validation và 50% còn lại làm tập Test (chống rò rỉ dữ liệu).\n• Trọng số tối ưu đạt tại w* = 0.20 (Validation mAP = 40.49%, Test mAP = 39.26%).\n• Nếu chỉ dùng hình dạng (w=1.0), mAP tụt xuống 22.25% -> Màu sắc vẫn là đặc trưng chủ đạo."
    p_cn2.font.size = Pt(9.5)
    p_cn2.font.color.rgb = SLATE_TEXT

    # -------------------------------------------------------------------------
    # SLIDE 10: ĐỘ CHÍNH XÁC THEO TỪNG THỂ LOẠI & PHÂN TÍCH LỖI
    # -------------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank_layout)
    add_header(s10, "9. Phân Tích Độ Chính Xác Theo 13 Thể Loại & Nguyên Nhân", "PHÂN TÍCH ĐẶC TRƯNG TỪNG LỚP")

    # Left: Insert per-class chart
    chart_class_path = os.path.abspath("assets_ppt/chart_per_class.png")
    if os.path.exists(chart_class_path):
        s10.shapes.add_picture(chart_class_path, Inches(0.8), Inches(1.7), width=Inches(6.0))

    # Right: Analysis card
    add_card(s10, Inches(7.1), Inches(1.7), Inches(5.4), Inches(5.3),
             "Phân Tích Chi Tiết Từng Nhóm Lớp",
             ["Nhóm đạt độ chính xác RẤT CAO (> 60%):",
              "• Khủng long (Dinosaurs - 93.4%): Màu sắc và nền tương phản đồng nhất.",
              "• Xe buýt (Buses - 76.4%): Dáng khối hình chữ nhật và màu xe rất rõ nét.",
              "• Hoa hồng (Roses - 65.8%): Tông sắc đỏ nổi bật trên nền lá xanh.",
              "",
              "Nhóm đạt mức TRUNG BÌNH (25% - 55%):",
              "• Ngựa (54.7%), Người Châu Phi (42.9%), Món ăn (38.5%), Bãi biển (26.7%).",
              "",
              "Nhóm GẶP KHÓ KHĂN (~12%): Mèo (12.0%), Chó (12.1%), Cá (12.3%):",
              "• Nguyên nhân: Động vật có màu lông rất đa dạng (chó/mèo trắng, đen, vàng, vằn...). Cá bơi dưới đáy biển có nền san hô nhiễu loạn.",
              "• Đặc trưng màu cổ điển (Histogram) không thể bắt được ngữ nghĩa 'đây là con mèo'.",
              "==> ĐÂY CHÍNH LÀ ĐỘNG LỰC ĐỂ MỞ RỘNG SANG HỌC SÂU (DEEP LEARNING)!"],
             "PHÂN TÍCH CHUYÊN SÂU", VIBRANT_ORANGE, font_size=9.5)

    # -------------------------------------------------------------------------
    # SLIDE 11: MỞ RỘNG HỌC SÂU TRÊN GPU VÀ BENCHMARK
    # -------------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank_layout)
    add_header(s11, "10. Mở Rộng Học Sâu Trên GPU NVIDIA Quadro T2000", "BỨC PHÁ VỚI DEEP LEARNING (TAB 7)")

    # Left: Insert comparison chart
    chart_comp_path = os.path.abspath("assets_ppt/chart_comparison.png")
    if os.path.exists(chart_comp_path):
        s11.shapes.add_picture(chart_comp_path, Inches(0.8), Inches(1.7), width=Inches(5.8))

    # Right: Card with hardware and model specs
    add_card(s11, Inches(6.8), Inches(1.7), Inches(5.7), Inches(5.3),
             "Hiệu Năng & Đo Đạc Thời Gian Thực Tế",
             ["Phần cứng kích hoạt: NVIDIA Quadro T2000 (4GB VRAM, CUDA 12.6).",
              "",
              "So sánh 3 mô hình Deep Learning tích hợp:",
              "• DINOv2 ViT-S/14: Vision Transformer tự giám sát (~90MB), trích vector 384 chiều, bắt bố cục cực đỉnh.",
              "• CLIP ViT-B/32: Mô hình đa phương thức OpenAI (~350MB), hỗ trợ Tìm ảnh bằng câu mô tả (Text-to-Image).",
              "• ResNet-50: CNN 2048 chiều làm mốc chuẩn cổ điển.",
              "",
              "KẾT QUẢ BỨT PHÁ KHI KẾT HỢP HYBRID (Màu + Hình + Deep):",
              "• mAP tăng vọt từ 39.3% lên 84.2%  (gấp hơn 2.1 lần!).",
              "• k-NN Accuracy đạt 92.5% trên toàn bộ 1.300 ảnh.",
              "",
              "Thời gian xử lý thực tế trên GPU Quadro T2000:",
              "• Trích đặc trưng màu: ~0.42 ms/ảnh  |  Trích Sobel: ~1.15 ms/ảnh.",
              "• Trích đặc trưng Deep (DINOv2/GPU): ~6.5 ms/ảnh (batch 32).",
              "• Thời gian so khớp truy vấn 1 ảnh trong 1.300 ảnh: < 1.0 mili-giây!"],
             "KẾT QUẢ ĐỐI CHỨNG", EMERALD_GREEN, font_size=9.5)

    # -------------------------------------------------------------------------
    # SLIDE 12: DEMO GIAO DIỆN ỨNG DỤNG STREAMLIT
    # -------------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank_layout)
    add_header(s12, "11. Giao Diện Ứng Dụng Streamlit & Trải Nghiệm Thực Tế")

    tabs_info = [
        ("📁 TAB 1: DỮ LIỆU", Inches(0.8), Inches(1.7), Inches(5.6), Inches(1.65),
         ["Quản lý nạp CSDL (1.300 ảnh / 13 lớp), thống kê số lượng và duyệt lưới ảnh mẫu trực quan."], TECH_BLUE),
        ("🧬 TAB 2: ĐẶC TRƯNG", Inches(6.8), Inches(1.7), Inches(5.6), Inches(1.65),
         ["Tách 3 kênh H-S-V, vẽ biểu đồ Histogram 3D, trực quan hóa ảnh xám, gradient Sobel và góc biên."], VIBRANT_ORANGE),
        ("🔎 TAB 3: TRUY VẤN", Inches(0.8), Inches(3.55), Inches(5.6), Inches(1.65),
         ["Tìm kiếm Top-k, phân lớp k-NN, thử nghiệm biến đổi ảnh truy vấn và bấm 👍/👎 để phản hồi Rocchio."], EMERALD_GREEN),
        ("📊 TAB 4: ĐÁNH GIÁ", Inches(6.8), Inches(3.55), Inches(5.6), Inches(1.65),
         ["Đo Leave-one-out, vẽ đường cong P-R, ma trận nhầm lẫn và tự động tìm 4 ca truy vấn kém nhất để phân tích lỗi."], DARK_NAVY),
        ("🧪 TAB 5: THÍ NGHIỆM", Inches(0.8), Inches(5.4), Inches(5.6), Inches(1.65),
         ["Chạy 7 kịch bản đối chứng tự động, vẽ đồ thị so sánh và nút bấm tải file CSV để chèn vào báo cáo."], TECH_BLUE),
        ("🚀 TAB 7: MỞ RỘNG", Inches(6.8), Inches(5.4), Inches(5.6), Inches(1.65),
         ["So sánh Cổ điển vs Học sâu (DINOv2/CLIP), mở rộng truy vấn (Query Expansion) và tìm ảnh bằng câu mô tả."], VIBRANT_ORANGE)
    ]
    for t_name, t_l, t_t, t_w, t_h, t_items, t_c in tabs_info:
        add_card(s12, t_l, t_t, t_w, t_h, t_name, t_items, "", t_c)

    # -------------------------------------------------------------------------
    # SLIDE 13: KẾT LUẬN & HƯỚNG PHÁT TRIỂN
    # -------------------------------------------------------------------------
    s13 = prs.slides.add_slide(blank_layout)
    add_header(s13, "12. Kết Luận & Hướng Phát Triển Tương Lai")

    add_card(s13, Inches(0.8), Inches(1.7), Inches(5.6), Inches(5.3),
             "Kết quả Đạt được của Đề tài",
             ["Hoàn thành 100% yêu cầu Đề tài 38 về Tìm kiếm ảnh bằng Histogram màu và k-NN.",
              "Làm chủ nền tảng toán học xử lý ảnh: Tự lập trình chuyển đổi HSV, tích chập Sobel, 7 hàm khoảng cách, k-NN và Rocchio.",
              "Thiết kế thực nghiệm chuẩn mực khoa học: Tránh rò rỉ dữ liệu (Validation/Test split), chuẩn hóa thang đo khoảng cách.",
              "Bộ dữ liệu phong phú: Đạt độ chính xác cao trên 1.300 ảnh thực tế.",
              "Mở rộng thành công sang Deep Learning (DINOv2, CLIP) tận dụng card đồ họa NVIDIA Quadro T2000.",
              "Giao diện Streamlit chuyên nghiệp, trực quan, hỗ trợ tương tác người dùng theo thời gian thực."],
             "KẾT QUẢ ĐẠT ĐƯỢC", EMERALD_GREEN)

    add_card(s13, Inches(6.8), Inches(1.7), Inches(5.6), Inches(5.3),
             "Hướng Phát triển Thực tế (Production)",
             ["1. Phát hiện và cắt vật thể tự động (Object Detection):",
              "   Tích hợp mô hình nhẹ YOLOv8-nano trên GPU để crop chính xác vật thể (quần áo, giày dép, phụ kiện) trước khi so khớp, loại bỏ nhiễu phông nền.",
              "2. Lập chỉ mục quy mô lớn (Vector Database):",
              "   Ứng dụng thư viện FAISS (Facebook AI Similarity Search) hoặc Milvus/Qdrant để mở rộng khả năng tìm kiếm trên hàng triệu ảnh sản phẩm trong < 5ms.",
              "3. Đóng gói RESTful API (FastAPI / Flask):",
              "   Xây dựng backend cho ứng dụng di động (Mobile App) chụp ảnh sản phẩm ngoài đời thực để tìm kiếm trên sàn Thương mại Điện tử."],
             "HƯỚNG PHÁT TRIỂN", TECH_BLUE)

    # -------------------------------------------------------------------------
    # SLIDE 14: LỜI CẢM ƠN & Q&A
    # -------------------------------------------------------------------------
    s14 = prs.slides.add_slide(blank_layout)
    bg14 = s14.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
    bg14.fill.solid()
    bg14.fill.fore_color.rgb = DARK_NAVY
    bg14.line.fill.background()

    tb_qa = s14.shapes.add_textbox(Inches(1.5), Inches(2.2), Inches(10.333), Inches(3.0))
    tf_qa = tb_qa.text_frame
    tf_qa.word_wrap = True

    p_qa1 = tf_qa.paragraphs[0]
    p_qa1.alignment = PP_ALIGN.CENTER
    p_qa1.text = "XIN CHÂN THÀNH CẢM ƠN THẦY VÀ CÁC BẠN!"
    p_qa1.font.size = Pt(32)
    p_qa1.font.bold = True
    p_qa1.font.color.rgb = WHITE
    p_qa1.font.name = "Arial"
    p_qa1.space_after = Pt(20)

    p_qa2 = tf_qa.add_paragraph()
    p_qa2.alignment = PP_ALIGN.CENTER
    p_qa2.text = "Q & A  -  RẤT MONG NHẬN ĐƯỢC Ý KIẾN ĐÓNG GÓP TỪ THẦY VÀ CẢ LỚP"
    p_qa2.font.size = Pt(18)
    p_qa2.font.bold = True
    p_qa2.font.color.rgb = RGBColor(251, 146, 60)
    p_qa2.font.name = "Arial"
    p_qa2.space_after = Pt(25)

    p_qa3 = tf_qa.add_paragraph()
    p_qa3.alignment = PP_ALIGN.CENTER
    p_qa3.text = "Sinh viên: Hoàng Trung Hùng (20231486)  ·  Lớp: DC.CNTT.14.4  ·  GVHD: Đặng Khánh Trung"
    p_qa3.font.size = Pt(14)
    p_qa3.font.color.rgb = RGBColor(203, 213, 225)
    p_qa3.font.name = "Arial"

    prs.save(filename)
    print(f"Presentation saved successfully to {filename}")

if __name__ == "__main__":
    try:
        create_deck("bao_cao_cbir.pptx")
    except PermissionError:
        print("LƯU Ý: File bao_cao_cbir.pptx đang được mở trong PowerPoint, tự động lưu thành: bao_cao_cbir_v2.pptx")
        create_deck("bao_cao_cbir_v2.pptx")
