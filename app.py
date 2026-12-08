"""Giao diện Streamlit cho đề tài 38: Tìm kiếm ảnh tương tự bằng histogram màu và k-NN.

Chạy:  streamlit run app.py
"""
import os
import sys
import json

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from core import transforms as T
from core.colorspace import rgb_to_hsv, rgb_to_gray
from core.dataset import load_folder, make_demo
from core.distances import all_names
from core.evaluate import summary_row
from core.experiments import (evaluate_config, make_index, exp_bins, exp_distances, exp_k, exp_color_modes,
                              exp_shape, tune_split, exp_robust, exp_timing)
from core.featcache import compute_blocks
from core.features import sobel
from core.retrieval import rank, knn_vote, rocchio
from core import verify
from core import deep
from core.fusion import dist_kwargs
from core.explain import block_contributions, color_bin_explanation
from core.hybrid import color_coverage, hybrid_scores, compose
from core.texture import lbp_codes, LUT
from core.experiments import exp_blocks, exp_learn_weights, exp_cross_dataset, BLOCK_NAMES
from core.featcache import get_blocks
from core.featcache import get_deep
from core.dataset import COREL, COREL_EN
from core.experiments import exp_deep_compare, exp_query_expansion

ACCENT, ORANGE, GREEN, GRAY = "#2563eb", "#f97316", "#16a34a", "#94a3b8"
HIST_ONLY = ("Chi-square", "Giao histogram", "Bhattacharyya")

st.set_page_config(page_title="CBIR · Histogram màu + k-NN", page_icon="🔎", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1280px;}
[data-testid="stMetric"] {background:#f3f5f9; border-radius:12px; padding:12px 16px;}
[data-testid="stMetricLabel"] p {font-size:0.82rem; color:#64748b;}
h1, h2, h3 {letter-spacing:-0.01em;}
.stTabs [data-baseweb="tab-list"] {gap: 6px;}
.stTabs [data-baseweb="tab"] {border-radius:8px 8px 0 0; padding:8px 16px;}
div[data-testid="stImage"] img {border-radius:8px;}
.small {font-size:0.85rem; color:#64748b;}
</style>""", unsafe_allow_html=True)

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                     "axes.grid": True, "grid.alpha": .25, "figure.dpi": 110})


# ------------------------------------------------------------------ tiện ích
def show_fig(fig):
    st.pyplot(fig, clear_figure=True, width="stretch")


def show_grid(items, ncols=5):
    for r in range(0, len(items), ncols):
        cols = st.columns(ncols)
        for c, (img, cap) in zip(cols, items[r:r + ncols]):
            c.image(img, caption=cap, width="stretch")


def show_df(df, key, fname="ketqua.csv", best=True):
    metric_cols = [c for c in ["mAP", "P@1", "P@5", "P@10", "kNN acc", "mAP (validation)", "mAP (test)"] if c in df]
    try:
        sty = df.style.format(precision=3)
        if best and metric_cols:
            sty = sty.highlight_max(subset=metric_cols, color="#dbeafe")
        st.dataframe(sty, width="stretch", hide_index=True)
    except Exception:
        st.dataframe(df, width="stretch", hide_index=True)
    st.download_button("⬇ Tải CSV (đưa vào báo cáo)", df.to_csv(index=False).encode("utf-8-sig"),
                       file_name=fname, mime="text/csv", key=f"dl_{key}")


def plot_metrics(df, xcol, ycols=("mAP", "kNN acc"), title="", categorical=False):
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    xs = df[xcol].astype(str).tolist() if categorical else df[xcol].tolist()
    pos = range(len(xs))
    colors = [ACCENT, ORANGE, GREEN, GRAY]
    if categorical:
        w = 0.8 / len(ycols)
        for i, y in enumerate(ycols):
            ax.bar([p + i * w for p in pos], df[y], width=w, label=y, color=colors[i])
        ax.set_xticks([p + w * (len(ycols) - 1) / 2 for p in pos])
        ax.set_xticklabels(xs, rotation=20, ha="right")
    else:
        for i, y in enumerate(ycols):
            ax.plot(xs, df[y], marker="o", label=y, color=colors[i])
    ax.set_xlabel(xcol)
    ax.set_title(title, loc="left", fontsize=10)
    ax.legend(frameon=False)
    ax.set_ylim(0, 1.02)
    fig.tight_layout()
    show_fig(fig)


def cfg_key(cfg):
    return json.dumps(cfg, sort_keys=True, default=list)


def pct(x):
    return f"{100 * x:.1f}%"


# ------------------------------------------------------------------ thanh bên
if "ds" not in st.session_state:
    st.session_state.ds = None


def do_load(folder, size, maxpc):
    bar = st.sidebar.progress(0.0, text="Đang đọc ảnh…")
    try:
        st.session_state.ds = load_folder(folder, size, maxpc or None, progress=lambda f: bar.progress(f))
        st.session_state.pop("rf", None)
        st.session_state.pop("eval", None)
        st.session_state.pop("exp", None)
    except Exception as e:
        st.sidebar.error(str(e))
    bar.empty()


with st.sidebar:
    st.markdown("## 🔎 CBIR\n**Histogram màu + k-NN**")
    st.caption("Đề tài 38 · Xử lý ảnh")
    st.markdown("##### 1 · Dữ liệu")
    folder = st.text_input("Thư mục ảnh", value="data/demo", help="Thư mục con = lớp, hoặc Corel-1k (0.jpg … 999.jpg)")
    size = st.selectbox("Kích thước chuẩn hóa (px)", [64, 96, 128, 192, 256], index=2)
    maxpc = st.number_input("Tối đa ảnh mỗi lớp (0 = tất cả)", 0, 5000, 0, step=10)
    c1, c2 = st.columns(2)
    if c1.button("Tải dữ liệu", width="stretch"):
        do_load(folder, size, maxpc)
    if c2.button("Tạo dữ liệu demo", width="stretch", help="Sinh 6 lớp ảnh tổng hợp để chạy thử"):
        make_demo("data/demo", per_class=30, size=128)
        do_load("data/demo", 128, 0)

    st.markdown("##### 2 · Đặc trưng màu")
    space = st.radio("Không gian màu", ["HSV", "RGB"], horizontal=True)
    if space == "HSV":
        bins = (st.slider("Bin H", 4, 36, 8), st.slider("Bin S", 2, 8, 4), st.slider("Bin V", 2, 8, 4))
    else:
        b = st.slider("Bin mỗi kênh", 4, 16, 8)
        bins = (b, b, b)
    mode_label = st.selectbox("Biểu diễn màu", ["Toàn ảnh", "Lưới (giữ vị trí)", "Color moments"])
    color_mode = {"Toàn ảnh": "global", "Lưới (giữ vị trí)": "grid", "Color moments": "moments"}[mode_label]
    grid = st.slider("Lưới n × n", 2, 4, 2) if color_mode == "grid" else 2

    st.markdown("##### 3 · Đặc trưng hình dạng")
    use_shape = st.checkbox("Thêm đặc trưng hình dạng (Sobel)", value=True)
    edge_bins, edge_thresh, w_shape = 12, 40.0, 0.5
    if use_shape:
        edge_bins = st.slider("Bin hướng biên", 6, 36, 12)
        edge_thresh = float(st.slider("Ngưỡng độ lớn biên", 0, 200, 40))
        w_shape = st.slider("Trọng số hình dạng", 0.0, 1.0, 0.3, 0.05,
                            help="d = (1−w)·d_màu + w·d_hình (mỗi d đã chuẩn hóa về cùng thang)")

    st.markdown("##### 4 · Độ đo & k-NN")
    dist = st.selectbox("Độ đo khoảng cách", all_names(), index=2)
    shape_dist = "Chi-square"
    if use_shape:
        shape_dist = st.selectbox("Độ đo cho hình dạng", ["Chi-square", "Euclidean", "Manhattan", "Cosine"], index=0)
    k = st.slider("k (k-NN)", 1, 30, 5)
    weighted = st.checkbox("Bỏ phiếu có trọng số 1/d", value=False)
    st.markdown("##### 5 · Học sâu (mở rộng)")
    deep_ok, deep_msg = deep.available()
    use_deep = st.checkbox("Thêm đặc trưng học sâu", value=False, disabled=not deep_ok,
                           help="Chỉ trích vector từ mạng đã huấn luyện sẵn, dùng làm mốc so sánh với đặc trưng cổ điển.")
    deep_model, w_deep = list(deep.MODELS)[0], 0.5
    if not deep_ok:
        st.caption("⚠ " + deep_msg)
    else:
        st.caption(deep.device_info()["text"])
    if use_deep:
        deep_model = st.selectbox("Mô hình", list(deep.MODELS), format_func=lambda m: m)
        st.caption(deep.MODELS[deep_model]["note"])
        w_deep = st.slider("Trọng số học sâu", 0.0, 1.0, 0.5, 0.05,
                           help="0 = chỉ cổ điển · 1 = chỉ học sâu. Phần còn lại chia cho màu/hình theo trọng số hình dạng.")
        if size < 224:
            st.caption("💡 Nên chọn kích thước chuẩn hóa 224 để mạng nhận ảnh đủ nét.")
    st.markdown("##### 6 · Kết cấu & BoVW (mở rộng)")
    use_texture = st.checkbox("Thêm đặc trưng kết cấu (LBP)", value=False,
                              help="Uniform LBP 8 láng giềng, 59 bin: mô tả kết cấu bề mặt.")
    texture_grid, w_texture = 1, 0.2
    if use_texture:
        texture_grid = st.slider("Lưới LBP n × n", 1, 3, 1)
        w_texture = st.slider("Trọng số kết cấu", 0.0, 1.0, 0.2, 0.05,
                              help="Phần trực tiếp của khoảng cách tổng; phần còn lại chia cho các khối khác.")
    use_bovw = st.checkbox("Thêm Bag of Visual Words (SIFT + K-Means)", value=False,
                           help="Từ vựng thị giác học bằng K-Means tự cài đặt trên SIFT dày.")
    bovw_k, bovw_step, w_bovw = 200, 8, 0.2
    if use_bovw:
        bovw_k = st.select_slider("Cỡ từ vựng K", options=[50, 100, 200, 300, 500], value=200)
        bovw_step = st.select_slider("Bước lấy mẫu SIFT (px)", options=[4, 8, 12, 16], value=8)
        w_bovw = st.slider("Trọng số BoVW", 0.0, 1.0, 0.2, 0.05)
        st.caption("Lần đầu sẽ xây từ vựng bằng K-Means (vài chục giây), sau đó dùng cache.")
    learned = st.session_state.get("learned_w")
    use_learned = False
    if learned:
        use_learned = st.checkbox("Dùng trọng số đã học (Thí nghiệm 9)", value=False,
                                  help="Ghi đè các thanh trọng số ở trên bằng trọng số học được.")
        if use_learned:
            st.caption(", ".join(f"{BLOCK_NAMES[b]} {v:.2f}" for b, v in learned.items()))
    if color_mode == "moments" and dist in HIST_ONLY:
        st.warning(f"{dist} chỉ dùng cho histogram. Tạm dùng Euclidean cho color moments.")
        dist = "Euclidean"

cfg = dict(space=space, bins=bins, color_mode=color_mode, grid=grid, use_shape=use_shape,
           edge_bins=edge_bins, edge_thresh=edge_thresh, w_shape=w_shape,
           color_dist=dist, shape_dist=shape_dist, k=k, weighted=weighted,
           use_deep=use_deep, deep_model=deep_model, w_deep=w_deep, deep_dist="Cosine",
           use_texture=use_texture, texture_grid=texture_grid, w_texture=w_texture, texture_dist="Chi-square",
           use_bovw=use_bovw, bovw_k=bovw_k, bovw_step=bovw_step, w_bovw=w_bovw, bovw_dist="Chi-square",
           weights=dict(learned) if (learned and use_learned) else None)
FEAT_KEYS = ("space", "bins", "color_mode", "grid", "use_shape", "edge_bins", "edge_thresh", "use_deep", "deep_model",
             "use_texture", "texture_grid", "use_bovw", "bovw_k", "bovw_step")

if st.session_state.ds is None and os.path.isdir("data/demo"):
    do_load("data/demo", 128, 0)
ds = st.session_state.ds

st.title("Tìm kiếm ảnh tương tự bằng histogram màu và k-NN")
st.caption("Histogram màu + đặc trưng hình dạng + k-NN · tự cài đặt: HSV, histogram, Sobel, các độ đo, k-NN, đánh giá")

if ds is None:
    st.info("Chưa có dữ liệu. Nhập thư mục ảnh ở thanh bên rồi bấm **Tải dữ liệu**, "
            "hoặc bấm **Tạo dữ liệu demo** để chạy thử.")
    st.stop()
cfg["ds_key"] = ds.key


@st.cache_resource(show_spinner="Đang trích đặc trưng…")
def get_index(ds_key, fkey, _ds, _cfg):
    return make_index(_ds, _cfg)


index = get_index(ds.key, cfg_key({k_: cfg[k_] for k_ in FEAT_KEYS}), ds, cfg)
cname = lambda c: ds.class_names[int(c)]

tabs = st.tabs(["📁 Dữ liệu", "🧬 Đặc trưng", "🔎 Truy vấn", "📊 Đánh giá", "🧪 Thí nghiệm", "✅ Kiểm chứng", "🚀 Mở rộng"])

# ================================================================== TAB 1 · DỮ LIỆU
with tabs[0]:
    c = st.columns(4)
    c[0].metric("Số ảnh", ds.n)
    c[1].metric("Số lớp", ds.n_classes)
    c[2].metric("Kích thước", f"{ds.size}×{ds.size}")
    c[3].metric("Số chiều đặc trưng", sum(v.shape[1] for v in index.blocks.values()))
    cnt = np.bincount(ds.labels, minlength=ds.n_classes)
    l, r = st.columns([1, 2])
    with l:
        st.markdown("**Số ảnh mỗi lớp**")
        st.dataframe(pd.DataFrame({"Lớp": ds.class_names, "Số ảnh": cnt}), hide_index=True, width="stretch")
    with r:
        st.markdown("**Xem ảnh mẫu**")
        cc = st.selectbox("Lớp", range(ds.n_classes), format_func=cname, key="gal_cls")
        n_show = st.slider("Số ảnh hiển thị", 6, 24, 12, step=6, key="gal_n")
        ids = np.where(ds.labels == cc)[0][:n_show]
        show_grid([(ds.images[i], os.path.basename(ds.paths[i])) for i in ids], 6)

# ================================================================== TAB 2 · ĐẶC TRƯNG
with tabs[1]:
    c1, c2 = st.columns([1, 2])
    fc = c1.selectbox("Lớp", range(ds.n_classes), format_func=cname, key="f_cls")
    ids = np.where(ds.labels == fc)[0]
    fi = c2.slider("Ảnh thứ", 1, len(ids), 1, key="f_img") - 1
    gi = int(ids[fi])
    im = ds.images[gi]
    hsv = rgb_to_hsv(im)

    hue_rgb = cv2.cvtColor(np.stack([hsv[..., 0], np.ones_like(hsv[..., 0]), np.ones_like(hsv[..., 0])], -1)
                           .astype(np.float32), cv2.COLOR_HSV2RGB)
    if space == "HSV":
        hq = np.minimum((hsv[..., 0] / 360 * bins[0]).astype(int), bins[0] - 1)
        sq = np.minimum((hsv[..., 1] * bins[1]).astype(int), bins[1] - 1)
        vq = np.minimum((hsv[..., 2] * bins[2]).astype(int), bins[2] - 1)
        qimg = cv2.cvtColor(np.stack([(hq + .5) / bins[0] * 360, (sq + .5) / bins[1], (vq + .5) / bins[2]], -1)
                            .astype(np.float32), cv2.COLOR_HSV2RGB)
        qimg = (qimg * 255).clip(0, 255).astype(np.uint8)
    else:
        bb = np.array(bins)
        qimg = (((np.minimum((im.astype(float) / 256 * bb).astype(int), bb - 1) + .5) / bb) * 256).astype(np.uint8)

    st.markdown("##### Ảnh và các kênh màu")
    show_grid([(im, "Ảnh gốc"), (qimg, f"Sau lượng tử hóa ({space} {'×'.join(map(str, bins))})"),
               ((hue_rgb * 255).astype(np.uint8), "Kênh H (màu sắc)"),
               ((hsv[..., 1] * 255).astype(np.uint8), "Kênh S (độ bão hòa)"),
               ((hsv[..., 2] * 255).astype(np.uint8), "Kênh V (độ sáng)")], 5)

    st.markdown("##### Histogram màu")
    from core.features import color_hist
    h = color_hist(im, space, bins).reshape(bins)
    names = ["H", "S", "V"] if space == "HSV" else ["R", "G", "B"]
    fig, axs = plt.subplots(1, 4, figsize=(13, 2.7), gridspec_kw={"width_ratios": [2.2, 1, 1, 1]})
    flat = h.ravel()
    axs[0].bar(range(len(flat)), flat, width=1, color=ACCENT)
    axs[0].set_title(f"Histogram 3D ({len(flat)} chiều)", loc="left", fontsize=9)
    for a in range(3):
        m = h.sum(axis=tuple(j for j in range(3) if j != a))
        axs[a + 1].bar(range(len(m)), m, color=[ACCENT, ORANGE, GREEN][a])
        axs[a + 1].set_title(f"Biên kênh {names[a]}", loc="left", fontsize=9)
    fig.tight_layout()
    show_fig(fig)

    st.markdown("##### Đặc trưng hình dạng (Sobel)")
    gray = rgb_to_gray(im)
    mag, ang, _, _ = sobel(gray)
    mask = mag > edge_thresh
    theta = np.degrees(ang) % 180
    ih = np.minimum((theta / 180 * edge_bins).astype(int), edge_bins - 1)
    eh = np.bincount(ih[mask], weights=mag[mask], minlength=edge_bins)
    eh = eh / eh.sum() if eh.sum() > 0 else eh
    a1, a2, a3 = st.columns([1, 1, 2])
    a1.image((mag / max(mag.max(), 1e-9) * 255).astype(np.uint8), caption="Độ lớn gradient |G|", width="stretch")
    a2.image((mask * 255).astype(np.uint8), caption=f"Pixel biên (|G| > {edge_thresh:.0f}) · mật độ {pct(mask.mean())}",
             width="stretch")
    with a3:
        fig, ax = plt.subplots(figsize=(5.5, 2.8))
        ax.bar(range(edge_bins), eh, color=ORANGE)
        ax.set_xticks(range(edge_bins))
        ax.set_xticklabels([f"{int(i * 180 / edge_bins)}°" for i in range(edge_bins)], rotation=60, fontsize=7)
        ax.set_title("Histogram hướng biên (0–180°, trọng số |G|)", loc="left", fontsize=9)
        fig.tight_layout()
        show_fig(fig)

    st.markdown("##### Kết cấu (LBP) và từ vựng thị giác (BoVW)")
    codes = LUT[lbp_codes(gray)]
    lb1, lb2, lb3 = st.columns([1, 2, 2])
    lb1.image((codes / 58 * 255).astype(np.uint8), caption="Nhãn LBP đồng dạng (0–58)", width="stretch")
    with lb2:
        fig, ax = plt.subplots(figsize=(5.2, 2.6))
        hh = np.bincount(codes.ravel(), minlength=59) / codes.size
        ax.bar(range(59), hh, color=GREEN)
        ax.set_title("Histogram LBP (58 mẫu đồng dạng + 1 nhãn 'khác')", loc="left", fontsize=9)
        fig.tight_layout()
        show_fig(fig)
    with lb3:
        if "bovw" in index.blocks:
            fig, ax = plt.subplots(figsize=(5.2, 2.6))
            ax.bar(range(index.blocks["bovw"].shape[1]), index.blocks["bovw"][gi], width=1, color=ACCENT)
            ax.set_title(f"Histogram từ vựng thị giác (K={bovw_k})", loc="left", fontsize=9)
            fig.tight_layout()
            show_fig(fig)
        else:
            st.caption("Bật **Bag of Visual Words** ở thanh bên (mục 6) để xem histogram từ vựng của ảnh này.")

    with st.expander("Công thức và ý tưởng (để trình bày)"):
        st.markdown(r"""
- **RGB → HSV:** $V=\max(R,G,B)$, $S=(V-\min)/V$, $H$ tính theo kênh lớn nhất (×60°). HSV tách màu sắc khỏi độ sáng nên bền hơn với thay đổi chiếu sáng.
- **Histogram 3D:** lượng tử mỗi kênh thành $n_H\times n_S\times n_V$ bin, đếm số pixel rồi chuẩn hóa L1 (tổng = 1).
- **Sobel:** $G_x,G_y$ bằng tương quan với nhân 3×3; $|G|=\sqrt{G_x^2+G_y^2}$, $\theta=\arctan(G_y/G_x)$. Histogram hướng biên cộng $|G|$ của các pixel biên vào bin theo $\theta$.
- **Chi-square:** $d=\tfrac12\sum (p_i-q_i)^2/(p_i+q_i)$ · **Giao histogram:** $d=1-\sum\min(p_i,q_i)$ · **Bhattacharyya:** $d=\sqrt{1-\sum\sqrt{p_iq_i}}$.
- **Kết hợp:** $d=(1-w)\,\tilde d_{màu}+w\,\tilde d_{hình}$, trong đó $\tilde d$ chia cho khoảng cách trung bình giữa các cặp ảnh trong CSDL để hai thang đo tương đương.
""")

# ================================================================== TAB 3 · TRUY VẤN
with tabs[2]:
    left, right = st.columns([1, 2])
    with left:
        src = st.radio("Nguồn ảnh truy vấn", ["Ảnh trong CSDL", "Tải ảnh lên"], horizontal=True)
        qimg_raw, qdb, qid = None, None, None
        if src == "Ảnh trong CSDL":
            qc = st.selectbox("Lớp", range(ds.n_classes), format_func=cname, key="q_cls")
            ids = np.where(ds.labels == qc)[0]
            qi = st.slider("Ảnh thứ", 1, len(ids), 1, key="q_img") - 1
            qdb = int(ids[qi])
            qimg_raw, qid = ds.images[qdb], f"db{qdb}"
        else:
            up = st.file_uploader("Chọn ảnh", type=["jpg", "jpeg", "png", "bmp", "webp"])
            if up is not None:
                qimg_raw = np.asarray(Image.open(up).convert("RGB").resize((ds.size, ds.size), Image.BILINEAR), np.uint8)
                qid = f"up{up.name}{up.size}"
        with st.expander("Biến đổi ảnh truy vấn (thử độ bền)"):
            tname = st.selectbox("Phép biến đổi", ["(không)"] + list(T.TRANSFORMS), key="q_tf")
            tval = None
            if tname != "(không)":
                fn_t, plabel, vals = T.TRANSFORMS[tname]
                tval = st.select_slider(plabel, options=vals, value=vals[-1], key="q_tv")
        topn = st.slider("Số kết quả hiển thị", 5, 20, 10, 5)

    if qimg_raw is None:
        right.info("Hãy chọn hoặc tải một ảnh để truy vấn.")
    else:
        qimg = qimg_raw if tname == "(không)" else T.TRANSFORMS[tname][0](qimg_raw, tval)
        with left:
            st.image(qimg, caption="Ảnh truy vấn" + (f" · {tname} = {tval}" if tval is not None else ""),
                     width="stretch")

        sig = cfg_key({**{k_: cfg[k_] for k_ in FEAT_KEYS}, "q": qid, "t": [tname, tval]})
        if qdb is not None and tname == "(không)":
            qb = {kk: index.blocks[kk][qdb] for kk in index.blocks}
        else:
            blk = compute_blocks(qimg[None], cfg)
            qb = {kk: v[0] for kk, v in blk.items()}
        rf = st.session_state.get("rf")
        rf_active = bool(rf and rf["sig"] == sig)
        qb_use = rf["q"] if rf_active else qb
        ver = rf["ver"] if rf_active else 0

        d = index.distances(qb_use, **dist_kwargs(cfg))
        top = rank(d, topn, exclude=qdb)
        st.session_state["last_top"] = (sig, ver, [int(t) for t in top])

        with right:
            with st.expander("Phản hồi liên quan (Rocchio) — đánh dấu 👍/👎 ở kết quả rồi tìm lại"):
                p1, p2, p3 = st.columns(3)
                al = p1.number_input("α (truy vấn gốc)", 0.0, 2.0, 1.0, 0.05)
                be = p2.number_input("β (ảnh đúng)", 0.0, 2.0, 0.75, 0.05)
                ga = p3.number_input("γ (ảnh sai)", 0.0, 2.0, 0.15, 0.05)
                b1, b2 = st.columns(2)
                if b1.button("🔁 Tìm lại theo phản hồi", width="stretch"):
                    lsig, lver, lidx = st.session_state["last_top"]
                    marks = [st.session_state.get(f"fb_{sig}_{lver}_{r_}", "–") for r_ in range(len(lidx))]
                    relv = [lidx[i] for i, m in enumerate(marks) if m == "👍"]
                    nonr = [lidx[i] for i, m in enumerate(marks) if m == "👎"]
                    base_q = rf["q"] if rf_active else qb
                    st.session_state["rf"] = dict(sig=sig, ver=lver + 1,
                                                  q=rocchio(index, base_q, relv, nonr, al, be, ga))
                    st.rerun()
                if b2.button("✖ Xóa phản hồi", width="stretch"):
                    st.session_state.pop("rf", None)
                    st.rerun()
                if rf_active:
                    st.success(f"Đang dùng vector truy vấn đã cập nhật (lần {ver}).")

            pred, votes = knn_vote(d, ds.labels, ds.n_classes, cfg["k"], cfg["weighted"], exclude=qdb)
            m = st.columns(4)
            m[0].metric(f"Dự đoán (k={cfg['k']})", cname(pred))
            if qdb is not None:
                m[1].metric("Lớp thật", cname(ds.labels[qdb]))
                rel = ds.labels[top] == ds.labels[qdb]
                m[2].metric(f"Precision@{topn}", pct(rel.mean()))
                m[3].metric("k-NN đúng?", "✅" if pred == ds.labels[qdb] else "❌")
            else:
                m[1].metric("Độ tin cậy phiếu", pct(votes.max() / max(votes.sum(), 1e-9)))

            items = []
            for r_, j in enumerate(top):
                mark = ""
                if qdb is not None:
                    mark = "✅ " if ds.labels[j] == ds.labels[qdb] else "❌ "
                items.append((ds.images[j], f"#{r_ + 1} {mark}{cname(ds.labels[j])} · d={d[j]:.3f}"))
            for r0 in range(0, len(items), 5):
                cols = st.columns(5)
                for ci, (img, cap) in enumerate(items[r0:r0 + 5]):
                    rr = r0 + ci
                    cols[ci].image(img, caption=cap, width="stretch")
                    cols[ci].radio("fb", ["–", "👍", "👎"], horizontal=True, label_visibility="collapsed",
                                   key=f"fb_{sig}_{ver}_{rr}")

            with st.expander("🔍 Giải thích: vì sao ảnh kết quả giống ảnh truy vấn?"):
                pick = st.selectbox("Chọn kết quả", range(len(top)), format_func=lambda r_: f"#{r_ + 1} · {cname(ds.labels[top[r_]])}",
                                    key="explain_pick")
                jx = int(top[pick])
                contrib = block_contributions(index, qb_use, jx, cfg)
                e1, e2 = st.columns([1, 1])
                with e1:
                    st.image(ds.images[jx], caption=f"Kết quả #{pick + 1} · d={d[jx]:.3f}", width="stretch")
                with e2:
                    dfc = pd.DataFrame(contrib)
                    fig, ax = plt.subplots(figsize=(5, 2.6))
                    ax.barh([BLOCK_NAMES[b] for b in dfc["Khối"]], dfc["Đóng góp (w·d)"], color=ORANGE)
                    ax.invert_yaxis()
                    ax.set_xlabel("Đóng góp vào khoảng cách tổng (nhỏ = giống)")
                    fig.tight_layout()
                    show_fig(fig)
                st.dataframe(dfc.assign(**{"Khối": dfc["Khối"].map(BLOCK_NAMES)}).style.format(precision=3),
                             hide_index=True, width="stretch")
                if cfg["color_mode"] == "global":
                    ex_ = color_bin_explanation(qb_use["color"], index.blocks["color"][jx], cfg["space"], cfg["bins"])
                    st.markdown(f"**Màu:** hai ảnh chung **{pct(ex_['overlap_total'])}** khối lượng màu (giao histogram).")

                    def swatches(rows, kind):
                        h = "<table style='width:100%;font-size:0.85rem'><tr><th></th><th align=left>Bin màu</th>" \
                            "<th>Truy vấn</th><th>Kết quả</th></tr>"
                        for r_ in rows:
                            h += (f"<tr><td><span style='display:inline-block;width:22px;height:22px;border-radius:4px;"
                                  f"background:rgb{r_['rgb']}'></span></td><td>{r_['label']}</td>"
                                  f"<td align=center>{pct(r_['query'])}</td><td align=center>{pct(r_['result'])}</td></tr>")
                        return h + "</table>"
                    c1_, c2_ = st.columns(2)
                    c1_.markdown("**Màu chung nhiều nhất**")
                    c1_.markdown(swatches(ex_["shared"], "s"), unsafe_allow_html=True)
                    c2_.markdown("**Màu khác nhau nhiều nhất**")
                    c2_.markdown(swatches(ex_["different"], "d"), unsafe_allow_html=True)
                else:
                    st.caption("Giải thích theo bin màu chỉ hỗ trợ biểu diễn màu *Toàn ảnh*.")
                if "shape" in qb_use and "shape" in index.blocks:
                    fig, ax = plt.subplots(figsize=(6, 2.3))
                    nb_ = len(qb_use["shape"]) - 1
                    xs = np.arange(nb_)
                    ax.bar(xs - 0.2, qb_use["shape"][:nb_], width=0.4, label="Truy vấn", color=ACCENT)
                    ax.bar(xs + 0.2, index.blocks["shape"][jx][:nb_], width=0.4, label="Kết quả", color=ORANGE)
                    ax.set_title("Histogram hướng biên", loc="left", fontsize=9)
                    ax.legend(frameon=False, fontsize=8)
                    fig.tight_layout()
                    show_fig(fig)

            with st.expander("Phiếu bầu k-NN theo lớp"):
                fig, ax = plt.subplots(figsize=(6, 2.6))
                colors = [ORANGE if i == pred else GRAY for i in range(ds.n_classes)]
                ax.bar(ds.class_names, votes, color=colors)
                ax.set_ylabel("Tổng phiếu")
                plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
                fig.tight_layout()
                show_fig(fig)

# ================================================================== TAB 4 · ĐÁNH GIÁ
with tabs[3]:
    st.markdown("Đánh giá **leave-one-out**: mỗi ảnh lần lượt làm truy vấn, loại chính nó khỏi CSDL.")
    ekey = cfg_key({**cfg, "ds": ds.key})
    if st.button("▶ Chạy đánh giá với cấu hình hiện tại", type="primary"):
        bar = st.progress(0.0, text="Đang đánh giá…")
        res, _ = evaluate_config(ds, cfg, index=index)
        bar.empty()
        st.session_state["eval"] = (ekey, res)
    ev = st.session_state.get("eval")
    if not ev:
        st.info("Bấm nút để chạy.")
    elif ev[0] != ekey:
        st.warning("Cấu hình hoặc dữ liệu đã thay đổi từ lần chạy gần nhất. Bấm chạy lại để cập nhật.")
    if ev:
        res = ev[1]
        m = st.columns(6)
        m[0].metric("mAP", f"{res['mAP']:.3f}")
        m[1].metric("P@1", f"{res['P@1']:.3f}")
        m[2].metric("P@5", f"{res['P@5']:.3f}")
        m[3].metric("P@10", f"{res['P@10']:.3f}")
        m[4].metric("R@10", f"{res['R@10']:.3f}")
        m[5].metric(f"k-NN acc (k={cfg['k']})", f"{res['acc']:.3f}")

        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(5.5, 3.3))
            ax.plot(res["PR_recall"], res["PR_prec"], marker="o", color=ACCENT)
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision (nội suy, trung bình)")
            ax.set_ylim(0, 1.02)
            ax.set_title("Đường cong Precision–Recall", loc="left", fontsize=10)
            fig.tight_layout()
            show_fig(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(5.5, 3.3))
            ax.plot(range(1, len(res["P_curve"]) + 1), res["P_curve"], marker="o", ms=3, color=ORANGE)
            ax.set_xlabel("k (số kết quả trả về)")
            ax.set_ylabel("Precision@k")
            ax.set_ylim(0, 1.02)
            ax.set_title("Precision@k", loc="left", fontsize=10)
            fig.tight_layout()
            show_fig(fig)

        c1, c2 = st.columns(2)
        with c1:
            conf = res["confusion"]
            fig, ax = plt.subplots(figsize=(5.5, 4.4))
            ax.imshow(conf, cmap="Blues")
            ax.grid(False)
            ax.set_xticks(range(ds.n_classes))
            ax.set_yticks(range(ds.n_classes))
            ax.set_xticklabels(ds.class_names, rotation=40, ha="right", fontsize=8)
            ax.set_yticklabels(ds.class_names, fontsize=8)
            for i in range(ds.n_classes):
                for j in range(ds.n_classes):
                    ax.text(j, i, conf[i, j], ha="center", va="center", fontsize=8,
                            color="white" if conf[i, j] > conf.max() / 2 else "#1e293b")
            ax.set_xlabel("Dự đoán")
            ax.set_ylabel("Thật")
            ax.set_title("Ma trận nhầm lẫn (k-NN)", loc="left", fontsize=10)
            fig.tight_layout()
            show_fig(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(5.5, 4.4))
            ax.barh(ds.class_names, res["per_class_AP"], color=ACCENT)
            ax.invert_yaxis()
            ax.set_xlim(0, 1)
            ax.set_xlabel("AP trung bình của lớp")
            ax.set_title("AP theo lớp", loc="left", fontsize=10)
            fig.tight_layout()
            show_fig(fig)

        pc = pd.DataFrame({"Lớp": ds.class_names, "AP": res["per_class_AP"],
                           "Độ chính xác k-NN": np.diag(res["confusion"]) / np.maximum(res["confusion"].sum(1), 1)})
        show_df(pc, "perclass", "theo_lop.csv", best=False)

        st.markdown("##### Phân tích lỗi: các truy vấn kém nhất")
        worst = np.argsort(res["AP"])[:4]
        for w in worst:
            cols = st.columns([1.2, 1, 1, 1, 1, 1])
            cols[0].image(ds.images[w], caption=f"Truy vấn · {cname(ds.labels[w])} · AP={res['AP'][w]:.2f}",
                          width="stretch")
            for ci, j in enumerate(res["order"][w][:5]):
                ok = "✅" if ds.labels[j] == ds.labels[w] else "❌"
                cols[ci + 1].image(ds.images[j], caption=f"{ok} {cname(ds.labels[j])}", width="stretch")

# ================================================================== TAB 5 · THÍ NGHIỆM
with tabs[4]:
    st.markdown("Mỗi thí nghiệm lấy **cấu hình ở thanh bên làm gốc** và thay đổi một yếu tố. Kết quả xuất CSV cho chương 3.")
    if "exp" not in st.session_state:
        st.session_state["exp"] = {}
    EXP = st.session_state["exp"]
    exps = ["1 · Không gian màu & số bin", "2 · Độ đo khoảng cách", "3 · Giá trị k & cách bỏ phiếu",
            "4 · Thêm đặc trưng hình dạng & trọng số", "5 · Cách biểu diễn màu", "6 · Độ bền với biến đổi ảnh",
            "7 · Thời gian chạy", "8 · Khối bổ sung: kết cấu & BoVW", "9 · Học trọng số kết hợp",
            "10 · Bộ dữ liệu thứ hai"]
    ex = st.selectbox("Thí nghiệm", exps)
    eid = ex.split(" · ")[0]
    _off = {"use_deep": False, "use_texture": False, "use_bovw": False, "weights": None}
    base = ({**cfg, "use_shape": False, **_off} if eid in ("1", "2", "3", "5")
            else {**cfg, **_off} if eid == "4" else cfg)
    ek = ex + cfg_key({**base, "ds": ds.key})

    def run_exp(label, fn):
        bar = st.progress(0.0, text=label)
        try:
            out = fn(lambda f: bar.progress(min(f, 1.0), text=label))
        finally:
            bar.empty()
        return out

    if eid == "1":
        presets = {"HSV 8×4×4": ("HSV", (8, 4, 4)), "HSV 8×2×2": ("HSV", (8, 2, 2)), "HSV 12×3×3": ("HSV", (12, 3, 3)),
                   "HSV 16×4×4": ("HSV", (16, 4, 4)), "HSV 16×8×8": ("HSV", (16, 8, 8)),
                   "RGB 4×4×4": ("RGB", (4, 4, 4)), "RGB 8×8×8": ("RGB", (8, 8, 8)), "RGB 16×16×16": ("RGB", (16, 16, 16))}
        sel = st.multiselect("Cấu hình so sánh", list(presets), default=["HSV 8×4×4", "HSV 16×4×4", "HSV 16×8×8", "RGB 4×4×4", "RGB 8×8×8"])
        if st.button("▶ Chạy", key="run1") and sel:
            EXP[ek] = run_exp("Thí nghiệm 1…", lambda p: exp_bins(ds, base, [presets[s] for s in sel], p))
        if ek in EXP:
            df = EXP[ek]
            df.insert(0, "Cấu hình", df["Không gian"] + " " + df["Bins"])
            show_df(df, "e1", "tn1_khong_gian_mau.csv")
            plot_metrics(df, "Cấu hình", ("mAP", "kNN acc"), "RGB vs HSV và số bin", categorical=True)

    elif eid == "2":
        sel = st.multiselect("Độ đo", all_names(), default=all_names())
        if st.button("▶ Chạy", key="run2") and sel:
            EXP[ek] = run_exp("Thí nghiệm 2…", lambda p: exp_distances(ds, base, sel, p))
        if ek in EXP:
            df = EXP[ek]
            show_df(df, "e2", "tn2_do_do.csv")
            plot_metrics(df, "Độ đo", ("mAP", "kNN acc"), "So sánh độ đo khoảng cách", categorical=True)

    elif eid == "3":
        ks = st.multiselect("Các giá trị k", [1, 3, 5, 7, 9, 11, 15, 20, 30], default=[1, 3, 5, 7, 11, 15, 20, 30])
        if st.button("▶ Chạy", key="run3") and ks:
            EXP[ek] = run_exp("Thí nghiệm 3…", lambda p: exp_k(ds, base, sorted(ks), p))
        if ek in EXP:
            df = EXP[ek]
            show_df(df, "e3", "tn3_k.csv", best=False)
            fig, ax = plt.subplots(figsize=(6.5, 3.2))
            for mname, col in (("đa số", ACCENT), ("có trọng số", ORANGE)):
                s = df[df["Bỏ phiếu"] == mname]
                ax.plot(s["k"], s["kNN acc"], marker="o", label=mname, color=col)
            ax.set_xlabel("k")
            ax.set_ylabel("kNN accuracy")
            ax.legend(frameon=False, title="Bỏ phiếu")
            fig.tight_layout()
            show_fig(fig)

    elif eid == "4":
        st.caption("Dùng histogram màu toàn ảnh + hình dạng. Chọn trọng số trên tập **validation** rồi báo cáo trên tập **test** để tránh rò rỉ.")
        if st.button("▶ Chạy", key="run4"):
            ws = np.round(np.linspace(0, 1, 11), 2)
            sweep = run_exp("Quét trọng số…", lambda p: exp_shape(ds, {**cfg, "color_mode": "global"}, ws, p))
            tune, best = tune_split(ds, {**cfg, "color_mode": "global"}, ws)
            EXP[ek] = (sweep, tune, best)
        if ek in EXP:
            sweep, tune, best = EXP[ek]
            before = sweep[sweep["w_shape"] == 0].iloc[0]
            after = sweep[sweep["w_shape"] == best].iloc[0]
            c = st.columns(3)
            c[0].metric("Chỉ màu (w=0) · mAP", f"{before['mAP']:.3f}")
            c[1].metric(f"Màu + hình (w*={best}) · mAP", f"{after['mAP']:.3f}", f"{after['mAP'] - before['mAP']:+.3f}")
            c[2].metric("Chỉ hình (w=1) · mAP", f"{sweep[sweep['w_shape'] == 1].iloc[0]['mAP']:.3f}")
            st.markdown("**Quét trọng số (leave-one-out toàn bộ)**")
            show_df(sweep, "e4a", "tn4_quet_trong_so.csv")
            plot_metrics(sweep, "w_shape", ("mAP", "kNN acc"), "Ảnh hưởng trọng số hình dạng")
            st.markdown(f"**Chia validation / test** — trọng số tốt nhất trên validation: **w = {best}**")
            show_df(tune, "e4b", "tn4_val_test.csv")

    elif eid == "5":
        if st.button("▶ Chạy", key="run5"):
            EXP[ek] = run_exp("Thí nghiệm 5…", lambda p: exp_color_modes(ds, base, p))
        if ek in EXP:
            df = EXP[ek]
            show_df(df, "e5", "tn5_bieu_dien_mau.csv")
            plot_metrics(df, "Biểu diễn màu", ("mAP", "kNN acc"), "Toàn ảnh vs lưới vs moments", categorical=True)

    elif eid == "6":
        c1, c2 = st.columns(2)
        tn = c1.selectbox("Phép biến đổi", list(T.TRANSFORMS), key="rb_t")
        nq = c2.slider("Số ảnh truy vấn (ngẫu nhiên)", 30, max(30, ds.n), min(200, ds.n), 10)
        vals = T.TRANSFORMS[tn][2]
        st.caption(f"Tham số quét: {vals} · cấu hình hiện tại ({'màu + hình' if cfg['use_shape'] else 'chỉ màu'}). "
                   "Truy vấn là ảnh đã biến đổi, CSDL giữ nguyên.")
        ek6 = ek + tn + str(nq)
        if st.button("▶ Chạy", key="run6"):
            EXP[ek6] = run_exp("Thí nghiệm 6…", lambda p: exp_robust(ds, cfg, tn, vals, nq, p))
        if ek6 in EXP:
            df = EXP[ek6]
            show_df(df, "e6", "tn6_do_ben.csv")
            plot_metrics(df, "Tham số", ("mAP", "P@5", "kNN acc"), f"Độ bền: {tn}", categorical=True)

    elif eid == "7":
        sel = st.multiselect("Độ đo", all_names(), default=["Euclidean", "Chi-square", "Giao histogram", "Cosine"], key="tm_sel")
        if st.button("▶ Chạy", key="run7") and sel:
            EXP[ek] = run_exp("Thí nghiệm 7…", lambda p: exp_timing(ds, cfg, sel, p))
        if ek in EXP:
            df, meta = EXP[ek]
            c = st.columns(len(meta))
            for ci, (kk, vv) in zip(c, meta.items()):
                ci.metric(kk, vv)
            show_df(df, "e7", "tn7_thoi_gian.csv", best=False)
            fig, ax = plt.subplots(figsize=(6.5, 3.2))
            for nm, g in df.groupby("Độ đo"):
                ax.plot(g["Kích thước CSDL"], g["ms/truy vấn"], marker="o", label=nm)
            ax.set_xlabel("Kích thước CSDL (nhân bản)")
            ax.set_ylabel("ms / truy vấn")
            ax.legend(frameon=False)
            fig.tight_layout()
            show_fig(fig)

    elif eid == "8":
        st.caption("Từng khối riêng lẻ và các tổ hợp với trọng số cố định (ghi trong bảng). "
                   f"BoVW dùng K={cfg['bovw_k']}, bước {cfg['bovw_step']} px; kết cấu lưới {cfg['texture_grid']}×{cfg['texture_grid']}.")
        if st.button("▶ Chạy", key="run8"):
            EXP[ek] = run_exp("Thí nghiệm 8… (lần đầu xây từ vựng BoVW)", lambda p: exp_blocks(ds, cfg, p))
        if ek in EXP:
            df = EXP[ek]
            show_df(df, "e8", "tn8_khoi_bo_sung.csv")
            fig, ax = plt.subplots(figsize=(7, 4))
            ys = np.arange(len(df))
            ax.barh(ys - 0.2, df["mAP"], height=0.4, color=ACCENT, label="mAP")
            ax.barh(ys + 0.2, df["kNN acc"], height=0.4, color=ORANGE, label="kNN acc")
            ax.set_yticks(ys)
            ax.set_yticklabels(df["Cấu hình"], fontsize=8)
            ax.invert_yaxis()
            ax.set_xlim(0, 1.02)
            ax.legend(frameon=False)
            fig.tight_layout()
            show_fig(fig)

    elif eid == "9":
        st.caption("So sánh các cách chọn trọng số. Học trên 50% truy vấn (train), báo cáo trên 50% còn lại (test). "
                   "Khối dùng: màu, hình dạng, kết cấu, BoVW" + (" và học sâu." if cfg["use_deep"] else "."))
        c1, c2 = st.columns(2)
        seed9 = c1.number_input("Seed chia train/test", 0, 999, 0)
        step9 = c2.selectbox("Bước quét lưới", [0.25, 0.2, 0.1], index=0)
        ek9 = ek + str(seed9) + str(step9)
        if st.button("▶ Chạy", key="run9"):
            EXP[ek9] = run_exp("Thí nghiệm 9…", lambda p: exp_learn_weights(ds, cfg, int(seed9), step9, cfg["use_deep"], p))
        if ek9 in EXP:
            dfm, dfw, learned_w = EXP[ek9]
            show_df(dfm, "e9a", "tn9_hoc_trong_so.csv", best=False)
            st.markdown("**Trọng số của từng phương pháp**")
            show_df(dfw, "e9b", "tn9_trong_so.csv", best=False)
            fig, ax = plt.subplots(figsize=(6.5, 3))
            ax.bar([BLOCK_NAMES[b] for b in learned_w], list(learned_w.values()), color=GREEN)
            ax.set_title("Trọng số học được bằng hồi quy logistic", loc="left", fontsize=10)
            fig.tight_layout()
            show_fig(fig)
            if st.button("✅ Dùng trọng số logistic này cho toàn bộ ứng dụng"):
                st.session_state["learned_w"] = learned_w
                st.rerun()

    elif eid == "10":
        st.caption("Chạy cùng các cấu hình trên một bộ ảnh thứ hai để kiểm tra phương pháp có tổng quát không. "
                   "mAP giữa hai bộ không so trực tiếp được nếu số lớp khác nhau, hãy xem cột *mAP ngẫu nhiên*.")
        c1, c2 = st.columns([3, 1])
        f2 = c1.text_input("Thư mục bộ ảnh thứ hai", value="", placeholder="ví dụ data/flowers")
        if c2.button("Nạp bộ thứ hai", width="stretch") and f2:
            try:
                st.session_state["ds2"] = load_folder(f2, ds.size, int(maxpc) or None)
            except Exception as e:
                st.error(str(e))
        ds2 = st.session_state.get("ds2")
        if ds2 is None:
            st.info("Nạp một bộ ảnh thứ hai (thư mục con = lớp). Có thể dùng `python tools/prepare_dataset.py` để xuất Oxford Flowers hoặc Caltech-101.")
        else:
            st.success(f"Bộ thứ hai: {ds2.n} ảnh, {ds2.n_classes} lớp (cỡ {ds2.size}px).")
            F = {"use_shape": False, "use_texture": False, "use_bovw": False, "use_deep": False}
            presets = {
                "Chỉ màu": ({}, {"color": 1}),
                "Màu + hình dạng": ({"use_shape": True}, {"color": .7, "shape": .3}),
                "Màu + hình + kết cấu": ({"use_shape": True, "use_texture": True}, {"color": .5, "shape": .25, "texture": .25}),
                "Màu + hình + BoVW": ({"use_shape": True, "use_bovw": True}, {"color": .5, "shape": .25, "bovw": .25}),
                "Cổ điển đầy đủ (4 khối)": ({"use_shape": True, "use_texture": True, "use_bovw": True},
                                            {"color": .4, "shape": .2, "texture": .2, "bovw": .2}),
            }
            if deep_ok:
                presets["Chỉ học sâu"] = ({"use_deep": True}, {"deep": 1})
                presets["Màu + hình + học sâu"] = ({"use_shape": True, "use_deep": True}, {"color": .35, "shape": .15, "deep": .5})
            sel10 = st.multiselect("Cấu hình so sánh", list(presets), default=list(presets)[:3])
            dn1, dn2 = os.path.basename(os.path.abspath(folder)) or "bộ 1", os.path.basename(os.path.abspath(f2)) or "bộ 2"
            if dn1 == dn2:
                dn2 += " (2)"
            ek10 = ek + str(sel10) + ds2.key
            if st.button("▶ Chạy", key="run10") and sel10:
                cfgs = {n_: {**base, **F, **presets[n_][0], "weights": presets[n_][1], "color_mode": "global"} for n_ in sel10}
                EXP[ek10] = run_exp("Thí nghiệm 10…", lambda p: exp_cross_dataset({dn1: ds, dn2: ds2}, cfgs, p))
            if ek10 in EXP:
                df = EXP[ek10]
                show_df(df, "e10", "tn10_hai_bo_du_lieu.csv", best=False)
                pv = df.pivot(index="Cấu hình", columns="Bộ dữ liệu", values="mAP").reindex(sel10)
                fig, ax = plt.subplots(figsize=(7, 3.4))
                w_ = 0.8 / len(pv.columns)
                for i_, cn in enumerate(pv.columns):
                    ax.bar(np.arange(len(pv)) + i_ * w_, pv[cn], width=w_, label=cn, color=[ACCENT, ORANGE][i_ % 2])
                ax.set_xticks(np.arange(len(pv)) + w_ * (len(pv.columns) - 1) / 2)
                ax.set_xticklabels(pv.index, rotation=20, ha="right", fontsize=8)
                ax.set_ylabel("mAP")
                ax.set_ylim(0, 1.02)
                ax.legend(frameon=False)
                fig.tight_layout()
                show_fig(fig)

# ================================================================== TAB 6 · KIỂM CHỨNG
with tabs[5]:
    st.markdown("Đối chiếu bản **tự cài đặt** với OpenCV / NumPy và kiểm tra các tính chất cơ bản. "
                "Bảng này làm bằng chứng cài đặt đúng cho chương 2–3.")
    ns = st.slider("Số ảnh mẫu để đối chiếu", 3, 30, 10)
    if st.button("▶ Chạy kiểm chứng", type="primary"):
        st.session_state["verify"] = verify.run_all(ds.images, ns)
    vr = st.session_state.get("verify")
    if vr:
        dfv = pd.DataFrame(vr)
        ok = int((dfv["Kết quả"] == "ĐẠT").sum())
        (st.success if ok == len(dfv) else st.error)(f"{ok}/{len(dfv)} kiểm tra đạt")
        dfv["Kết quả"] = dfv["Kết quả"].map({"ĐẠT": "✅ ĐẠT", "KHÔNG ĐẠT": "❌ KHÔNG ĐẠT"})
        dfv["Sai số lớn nhất"] = dfv["Sai số lớn nhất"].map(lambda x: f"{x:.2e}")
        dfv["Ngưỡng"] = dfv["Ngưỡng"].map(lambda x: f"{x:.0e}" if x else "0")
        st.dataframe(dfv, hide_index=True, width="stretch")
        st.download_button("⬇ Tải CSV", dfv.to_csv(index=False).encode("utf-8-sig"), "kiem_chung.csv", "text/csv")


# ================================================================== TAB 7 · MỞ RỘNG
with tabs[6]:
    st.markdown("Phần **mở rộng**: đặt đặc trưng học sâu cạnh đặc trưng cổ điển trên cùng bộ đánh giá. "
                "Phần cốt lõi của đề vẫn là histogram + k-NN tự cài đặt ở các tab trước.")
    if "ext" not in st.session_state:
        st.session_state["ext"] = {}
    EXT = st.session_state["ext"]
    if not deep_ok:
        st.warning(deep_msg)
        with st.expander("Hướng dẫn cài PyTorch (Windows)"):
            st.markdown("""
1. Mở https://pytorch.org → **Get Started** → chọn *Stable · Windows · Pip · Python · CUDA* (chọn phiên bản CUDA thấp nhất được liệt kê nếu không chắc), chép lệnh `pip install ...` chạy trong cùng môi trường Python.
2. Cài thêm: `pip install timm open_clip_torch`
3. Kiểm tra: `python check_gpu.py` rồi chạy lại ứng dụng.
""")

    # ---------- A. cổ điển vs học sâu
    st.subheader("A · Cổ điển vs học sâu vs kết hợp")
    st.caption("Cùng leave-one-out, cùng chỉ số. Kết hợp: d = (1−w)·d_cổ điển + w·d_học sâu.")
    models = st.multiselect("Mô hình so sánh", list(deep.MODELS), default=[list(deep.MODELS)[0]], disabled=not deep_ok)
    wts = np.round(np.linspace(0, 1, 11), 2)
    kA = "A" + cfg_key({**cfg, "ds": ds.key, "m": models})
    if st.button("▶ Chạy so sánh", disabled=not (deep_ok and models), key="runA"):
        bar = st.progress(0.0, text="Trích đặc trưng học sâu (lần đầu sẽ lâu, sau đó dùng cache)…")
        try:
            EXT[kA] = exp_deep_compare(ds, cfg, models, wts, lambda f: bar.progress(min(f, 1.0)))
        except Exception as e:
            st.error(f"Lỗi: {e}")
        bar.empty()
    if kA in EXT:
        summ, sweep = EXT[kA]
        show_df(summ, "extA1", "mo_rong_so_sanh.csv")
        plot_metrics(summ.assign(**{"Phương pháp": summ["Phương pháp"].str.slice(0, 28)}), "Phương pháp",
                     ("mAP", "kNN acc"), "Cổ điển vs học sâu", categorical=True)
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        for mname, g in sweep.groupby("Mô hình"):
            ax.plot(g["w_deep"], g["mAP"], marker="o", label=mname)
        ax.set_xlabel("w_deep")
        ax.set_ylabel("mAP")
        ax.legend(frameon=False)
        fig.tight_layout()
        show_fig(fig)
        with st.expander("Bảng quét w_deep"):
            show_df(sweep, "extA2", "mo_rong_quet_w_deep.csv", best=False)

    # ---------- B. query expansion
    st.subheader("B · Query expansion")
    st.caption("Truy vấn lần 1 → lấy trung bình vector truy vấn với m láng giềng đầu → truy vấn lần 2. Dùng cấu hình ở thanh bên.")
    ms = st.multiselect("Giá trị m", [0, 1, 2, 3, 5, 8], default=[0, 1, 2, 3, 5])
    kB = "B" + cfg_key({**cfg, "ds": ds.key, "ms": ms})
    if st.button("▶ Chạy query expansion", key="runB") and ms:
        bar = st.progress(0.0, text="Đang chạy…")
        EXT[kB] = exp_query_expansion(ds, cfg, sorted(ms), lambda f: bar.progress(min(f, 1.0)))
        bar.empty()
    if kB in EXT:
        dfq = EXT[kB]
        show_df(dfq, "extB", "mo_rong_query_expansion.csv")
        plot_metrics(dfq, "m (số láng giềng thêm vào)", ("mAP", "P@5", "kNN acc"), "Ảnh hưởng của m")

    # ---------- C. tìm bằng văn bản (CLIP)
    st.subheader("C · Tìm ảnh bằng câu mô tả (CLIP)")
    clip_key = "CLIP ViT-B/32"
    if not deep_ok:
        st.info("Cần cài PyTorch + open_clip_torch để dùng mục này.")
    else:
        if ds.size < 224:
            st.caption("💡 Nên nạp lại dữ liệu với kích thước 224 để CLIP nhận ảnh đủ nét.")
        c1, c2 = st.columns([3, 1])
        text = c1.text_input("Mô tả (tiếng Anh cho kết quả tốt nhất)", value="a bus on the street")
        topc = c2.slider("Số kết quả", 5, 20, 10, 5, key="clip_top")
        if st.button("🔍 Tìm", key="runC") and text.strip():
            with st.spinner("CLIP đang chạy…"):
                img_emb = get_deep(ds, clip_key)
                t_emb = deep.embed_text(clip_key, [text])[0]
                sims = img_emb @ t_emb
                EXT["C"] = (text, np.argsort(-sims)[:topc], sims)
        if "C" in EXT:
            tq, ids_c, sims = EXT["C"]
            st.markdown(f"Kết quả cho: **{tq}**")
            show_grid([(ds.images[j], f"#{r_ + 1} {cname(ds.labels[j])} · cos={sims[j]:.3f}")
                       for r_, j in enumerate(ids_c)], 5)

        with st.expander("Phân loại zero-shot bằng CLIP (không dùng nhãn huấn luyện) so với k-NN histogram"):
            default_prompts = COREL_EN if ds.class_names == COREL else ds.class_names
            txt = st.text_area("Mỗi dòng là mô tả tiếng Anh của một lớp, theo đúng thứ tự lớp: " + ", ".join(ds.class_names),
                               value="\n".join(default_prompts), height=170)
            prompts = [t.strip() for t in txt.splitlines() if t.strip()]
            if len(prompts) != ds.n_classes:
                st.warning(f"Cần đúng {ds.n_classes} dòng (đang có {len(prompts)}).")
            elif st.button("▶ Chạy zero-shot", key="runZ"):
                with st.spinner("Đang chạy…"):
                    img_emb = get_deep(ds, clip_key)
                    t_emb = deep.embed_text(clip_key, [f"a photo of {p}" for p in prompts])
                    pred = (img_emb @ t_emb.T).argmax(1)
                    conf = np.zeros((ds.n_classes, ds.n_classes), int)
                    np.add.at(conf, (ds.labels, pred), 1)
                    EXT["Z"] = (float((pred == ds.labels).mean()), conf)
            if "Z" in EXT:
                acc, conf = EXT["Z"]
                st.metric("Độ chính xác zero-shot (CLIP)", f"{acc:.3f}")
                st.dataframe(pd.DataFrame(conf, index=[f"Thật: {n}" for n in ds.class_names],
                                          columns=[f"Dự đoán: {n}" for n in ds.class_names]), width="stretch")


    # ---------- D. tìm kiếm lai
    st.subheader("D · Tìm kiếm lai (văn bản + màu, ảnh mẫu + văn bản)")
    if not deep_ok:
        st.info("Cần cài PyTorch + open_clip_torch để dùng mục này.")
    else:
        mode_h = st.radio("Kiểu tìm", ["Văn bản + màu", "Ảnh mẫu + văn bản"], horizontal=True, key="hy_mode")
        hq = st.text_input("Mô tả (tiếng Anh)", value="a bus", key="hy_text")
        topH = st.slider("Số kết quả", 5, 20, 10, 5, key="hy_top")
        if mode_h == "Văn bản + màu":
            cc1, cc2 = st.columns(2)
            col_hex = cc1.color_picker("Màu mong muốn", "#d62728")
            lam = cc2.slider("Trọng số màu λ", 0.0, 1.0, 0.5, 0.05,
                             help="0 = chỉ văn bản (CLIP) · 1 = chỉ màu (histogram HSV)")
            if st.button("🔍 Tìm lai", key="runH1") and hq.strip():
                with st.spinner("Đang chạy…"):
                    e_img = get_deep(ds, clip_key)
                    sims = e_img @ deep.embed_text(clip_key, [hq])[0]
                    hb = (16, 4, 4)
                    Hc = get_blocks(ds, {"space": "HSV", "bins": hb, "color_mode": "global", "grid": 2})["color"]
                    rgb = tuple(int(col_hex[i:i + 2], 16) for i in (1, 3, 5))
                    cov = color_coverage(Hc, hb, rgb)
                    EXT["H1"] = (hq, col_hex, lam, sims, cov)
            if "H1" in EXT:
                tq, ch_, lam_, sims, cov = EXT["H1"]
                score = hybrid_scores(sims, cov, lam_)
                st.markdown(f"**Chỉ văn bản** — “{tq}”")
                show_grid([(ds.images[j], f"{cname(ds.labels[j])} · cos={sims[j]:.2f}")
                           for j in np.argsort(-sims)[:topH]], 5)
                st.markdown(f"**Lai** — “{tq}” + màu {ch_} (λ={lam_:.2f})")
                show_grid([(ds.images[j], f"{cname(ds.labels[j])} · phủ màu {pct(cov[j])}")
                           for j in np.argsort(-score)[:topH]], 5)
        else:
            cc1, cc2, cc3 = st.columns([2, 2, 2])
            hc_ = cc1.selectbox("Lớp ảnh mẫu", range(ds.n_classes), format_func=cname, key="hy_cls")
            hid = np.where(ds.labels == hc_)[0]
            hi_ = cc2.slider("Ảnh mẫu thứ", 1, len(hid), 1, key="hy_img") - 1
            alpha = cc3.slider("Trọng số văn bản α", 0.0, 3.0, 1.0, 0.1,
                               help="0 = chỉ ảnh mẫu · lớn = nghiêng về mô tả")
            if st.button("🔍 Tìm lai", key="runH2") and hq.strip():
                with st.spinner("Đang chạy…"):
                    e_img = get_deep(ds, clip_key)
                    v = compose(e_img[int(hid[hi_])], deep.embed_text(clip_key, [hq])[0], alpha)
                    EXT["H2"] = (int(hid[hi_]), hq, alpha, e_img @ v)
            if "H2" in EXT:
                j0, tq, al_, sims = EXT["H2"]
                sims = sims.copy()
                sims[j0] = -np.inf
                a1, a2 = st.columns([1, 4])
                a1.image(ds.images[j0], caption="Ảnh mẫu", width="stretch")
                with a2:
                    st.markdown(f"Ảnh mẫu + “{tq}” (α={al_:.1f})")
                    show_grid([(ds.images[j], f"{cname(ds.labels[j])} · cos={sims[j]:.2f}")
                               for j in np.argsort(-sims)[:topH]], 5)
