# -*- coding: utf-8 -*-
"""Web demo — Ứng dụng học máy trong phát hiện bất thường lưu lượng mạng.

Nhóm đồ án TH_HOCMAY (ThS. Hoàng Quốc Việt) — thành viên 5: giao diện & demo.
Pipeline + mô hình tái lập 1:1 từ code huấn luyện của nhóm (LOF.py / One_ClassSVM.py).
Chạy: streamlit run app.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from theme import (AMBER, CYAN, CSS, EMERALD, RED, metric_row)  # noqa: E402
import core  # noqa: E402

st.set_page_config(
    page_title="Anomaly Detection — PortScan & Botnet",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------ Sidebar
with st.sidebar:
    st.markdown(
        f"""
        <div style="margin-bottom:14px">
          <div style="font-family:'Space Grotesk';font-size:22px;font-weight:700;
                      letter-spacing:-0.03em;line-height:1">ANOMALY&nbsp;DETECTOR</div>
          <div style="font-size:10px;letter-spacing:0.35em;color:{CYAN};
                      text-transform:uppercase;margin-top:4px">CIC-IDS2017 · Flow-based</div>
        </div>""",
        unsafe_allow_html=True,
    )
    st.divider()
    model_key = st.radio(
        "Thuật toán phát hiện",
        ["lof", "svm", "if"],
        format_func=lambda k: core.KEY_TO_LABEL[k],
        index=2,
        captions=[
            "Mật độ cục bộ — k=20, contamination 5%",
            "Ranh giới một lớp RBF — nu=0.05",
            "Cô lập điểm bằng cây ngẫu nhiên — 100 cây, contamination 5%",
        ],
    )
    st.divider()
    st.caption(
        "Huấn luyện học một lớp (One-Class) trên 30.000 luồng BENIGN · "
        "StandardScaler + PCA 23 thành phần (95% phương sai)."
    )
    st.caption("Nhãn gốc chỉ dùng để đối chiếu sau dự đoán.")

# ------------------------------------------------------------------ Load models
try:
    bundle, scaler, pca, models = core.load_pipeline()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

m_info = bundle["models"][model_key]
curves = bundle.get("curves", {}).get(model_key, {})

# ------------------------------------------------------------------ Hero
st.markdown(
    f"""
    <div class="hero">
      <h1>PHÁT HIỆN BẤT THƯỜNG</h1>
      <p>Học máy <span class="accent">không giám sát</span> trên lưu lượng mạng —
      huấn luyện một lớp chỉ từ lưu lượng <b>BENIGN</b>, phát hiện sai lệch theo thời gian thực của demo.</p>
      <div class="badge-row">
        <span class="badge">Dữ liệu <b>CIC-IDS2017</b></span>
        <span class="badge">Kiến trúc <b>One-Class</b></span>
        <span class="badge">Đặc trưng <b>67 → PCA 23</b></span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_analysis, tab_eval, tab_method = st.tabs(
    ["PHÂN TÍCH LƯU LƯỢNG", "KẾT QUẢ THỰC NGHIỆM", "PHƯƠNG PHÁP"])

# ================================================================== TAB 1
with tab_analysis:
    left, right = st.columns([1, 3])
    with left:
        src = st.radio(
            "Nguồn dữ liệu",
            ["Kịch bản demo", "Tải CSV lên"],
            horizontal=False,
        )
    with right:
        if src == "Kịch bản demo":
            scen = st.selectbox(
                "Chọn kịch bản",
                {
                    "demo_mixed.csv": "Hỗn hợp: 4.000 BENIGN + 600 Bot",
                    "demo_benign.csv": "Toàn BENIGN (1.000 luồng)",
                    "demo_bot.csv": "Toàn Bot (600 luồng)",
                }.keys(),
                format_func={
                    "demo_mixed.csv": "Hỗn hợp: 4.000 BENIGN + 600 Bot",
                    "demo_benign.csv": "Toàn BENIGN (1.000 luồng)",
                    "demo_bot.csv": "Toàn Bot (600 luồng)",
                }.get,
            )
            raw = core.load_demo_csv(scen)
        else:
            up = st.file_uploader(
                "CSV luồng mạng (CICIDS2017 format, cần cột Label để đối chiếu)",
                type=["csv"],
            )
            if up is None:
                st.info("⬆️ Tải CSV CICIDS2017 (ví dụ Friday-WorkingHours-Morning.pcap_ISCX.csv)")
                st.stop()
            raw = pd.read_csv(up, low_memory=False)

    # ------------------------------------------------ CSV quá lớn -> cắt bớt
    MAX_ROWS = 20000
    trunc_note = ""
    if len(raw) > MAX_ROWS:
        trunc_note = f" (phân tích {MAX_ROWS:,} dòng đầu của {len(raw):,} dòng)"
        raw = raw.head(MAX_ROWS)

    with st.spinner("Đang chuẩn hóa & suy luận…"):
        X = core.clean_upload(raw, bundle)
        res = core.predict_all(X, scaler, pca, models, model_key)
    scores, y_pred = res["scores"], res["pred"]
    y_true = core.parse_labels(raw, X)
    label_series = X.attrs.get("label")
    if label_series is None:
        for col in raw.columns:
            if col.strip().lower() == "label":
                label_series = raw[col].astype(str).str.strip()
                break

    # ------------------------------------------------ Verdict banner
    n_total = len(y_pred)
    n_anom = int(y_pred.sum())
    rate = n_anom / max(n_total, 1)
    is_alert = rate > 0.10
    banner_cls = "v-alert" if is_alert else "v-clean"
    banner_txt = "PHÁT HIỆN BẤT THƯỜNG" if is_alert else "LƯU LƯỢNG ỔN ĐỊNH"
    banner_sub = (
        f"{n_anom:,}/{n_total:,} luồng bất thường ({rate:.1%}) theo {core.KEY_TO_LABEL[model_key]}"
        + trunc_note
    )
    st.markdown(
        f"""
        <div class="verdict {banner_cls}">
          <div class="big">{banner_txt}</div>
          <div class="sub">{banner_sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ------------------------------------------------ Metric cards
    st.markdown(
        metric_row([
            ("Tổng luồng", f"{n_total:,}", CYAN),
            ("Bình thường", f"{n_total - n_anom:,}", EMERALD),
            ("Bất thường", f"{n_anom:,}", RED),
            ("Tỷ lệ cảnh báo", f"{rate:.1%}", AMBER),
            ("PCA components", str(res["n_components"]), CYAN),
        ]),
        unsafe_allow_html=True,
    )

    # ------------------------------------------------ Charts
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="sec"><span class="tick">▸</span> Kết quả phân loại</div>',
                    unsafe_allow_html=True)
        counts = pd.DataFrame(
            {"Số luồng": [n_total - n_anom, n_anom]},
            index=["Benign", "Anomaly"],
        )
        st.bar_chart(counts, color="#38bdf8")
    with c2:
        st.markdown('<div class="sec"><span class="tick">▸</span> Phân bố anomaly score</div>',
                    unsafe_allow_html=True)
        hist_vals, hist_edges = np.histogram(scores, bins=30)
        centers = (hist_edges[:-1] + hist_edges[1:]) / 2
        st.bar_chart(pd.DataFrame({"Số luồng": hist_vals}, index=np.round(centers, 4)),
                     color="#38bdf8")

    # ------------------------------------------------ Đối chiếu nhãn gốc
    if y_true is not None:
        st.markdown('<div class="sec"><span class="tick">▸</span> Đối chiếu nhãn gốc</div>',
                    unsafe_allow_html=True)
        m = core.metrics_from_labels(y_true.to_numpy(), y_pred)
        stm = pd.DataFrame({
            "Chỉ số": ["Accuracy", "Precision (lớp bất thường)", "Recall (lớp bất thường)",
                       "F1-score", "TP", "TN", "FP", "FN"],
            "Giá trị": [f"{m['accuracy']:.2%}", f"{m['precision']:.2%}",
                        f"{m['recall']:.2%}", f"{m['f1']:.2%}",
                        str(m["TP"]), str(m["TN"]), str(m["FP"]), str(m["FN"])],
        }).set_index("Chỉ số")
        c1, c2 = st.columns([1, 2])
        with c1:
            st.dataframe(stm, width="stretch")
        with c2:
            cm = pd.DataFrame(
                [[m["TN"], m["FP"]], [m["FN"], m["TP"]]],
                index=["Thực tế BENIGN", "Thực tế Bất thường"],
                columns=["Dự đoán BENIGN", "Dự đoán Bất thường"],
            )
            st.bar_chart(cm, stack=True, color=["#10b981", "#ef4444"], horizontal=True)

    # ------------------------------------------------ Bảng luồng đáng ngờ
    st.markdown('<div class="sec"><span class="tick">▸</span> Các luồng điểm bất thường cao nhất</div>',
                unsafe_allow_html=True)
    show = raw.head(n_total).copy()
    show["anomaly_score"] = np.round(scores, 5)
    show["prediction"] = np.where(y_pred == 1, "Anomaly", "Benign")
    cols_first = ["anomaly_score", "prediction"]
    if label_series is not None:
        show["label_goc"] = label_series.to_numpy()
        cols_first.append("label_goc")
    top = show.sort_values("anomaly_score", ascending=False).head(50)
    st.dataframe(top[cols_first + [c for c in show.columns if c not in cols_first + []][:8]],
                 width="stretch", height=320)

    st.download_button(
        "⬇️ Xuất kết quả CSV",
        data=show.to_csv(index=False).encode("utf-8-sig"),
        file_name="anomaly_results.csv",
        mime="text/csv",
    )

# ================================================================== TAB 2
with tab_eval:
    st.markdown('<div class="sec"><span class="tick">▸</span> Kết quả trên tập kiểm thử 57.274 mẫu '
                '(56.687 BENIGN / 587 Bot)</div>', unsafe_allow_html=True)
    st.caption("Số liệu chạy thật với random_state=42 — tái lập đúng pipeline nhóm "
               "(LOF, One-Class SVM khớp từng con số báo cáo).")

    rows = []
    for k in core.MODEL_KEYS:
        mi = bundle["models"][k]
        cv = bundle.get("curves", {}).get(k, {})
        rows.append({
            "Mô hình": core.KEY_TO_LABEL[k],
            "Accuracy": f"{mi['accuracy']:.2%}",
            "Precision": f"{mi['precision']:.2%}",
            "Recall": f"{mi['recall']:.2%}",
            "F1": f"{mi['f1']:.2%}",
            "ROC-AUC": f"{cv.get('roc_auc', 0):.4f}",
            "PR-AUC": f"{cv.get('pr_auc', 0):.4f}",
            "TP": mi["TP"], "FP": mi["FP"], "FN": mi["FN"], "TN": mi["TN"],
            "Fit (s)": mi["fit_seconds"],
        })
    st.dataframe(pd.DataFrame(rows).set_index("Mô hình"), width="stretch")

    st.markdown('<div class="sec"><span class="tick">▸</span> So sánh Recall & F1 lớp bất thường</div>',
                unsafe_allow_html=True)
    comp = pd.DataFrame(
        {core.KEY_TO_LABEL[k]: [bundle["models"][k]["recall"], bundle["models"][k]["f1"]]
         for k in core.MODEL_KEYS},
        index=["Recall", "F1"],
    )
    st.bar_chart(comp, horizontal=True)

    st.markdown('<div class="sec"><span class="tick">▸</span> Confusion Matrix (3 mô hình)</div>',
                unsafe_allow_html=True)
    cm_cols = st.columns(3)
    for col, k in zip(cm_cols, core.MODEL_KEYS):
        mi = bundle["models"][k]
        with col:
            cm = pd.DataFrame(
                [[mi["TN"], mi["FP"]], [mi["FN"], mi["TP"]]],
                index=["Thực tế BENIGN", "Thực tế Bot"],
                columns=["Dự đoán BENIGN", "Dự đoán Bot"],
            )
            st.caption(f"**{core.KEY_TO_LABEL[k]}**")
            st.bar_chart(cm, stack=True, color=["#10b981", "#ef4444"], horizontal=True)

    st.markdown('<div class="sec"><span class="tick">▸</span> Đường cong ROC & Precision–Recall</div>',
                unsafe_allow_html=True)
    if curves:
        roc_df = pd.DataFrame({"FPR": curves["fpr"], "TPR (Recall)": curves["tpr"]}).set_index("FPR")
        pr_df = pd.DataFrame({"Recall": curves["recall"], "Precision": curves["precision"]}).set_index("Recall")
        c1, c2 = st.columns(2)
        with c1:
            st.caption(f"ROC — AUC = {curves['roc_auc']:.4f} · {core.KEY_TO_LABEL[model_key]}")
            st.line_chart(roc_df, color="#38bdf8")
        with c2:
            st.caption(f"Precision–Recall — AP = {curves['pr_auc']:.4f} · {core.KEY_TO_LABEL[model_key]}")
            st.line_chart(pr_df, color="#f59e0b")

    st.info(
        "💡 **Đọc kết quả:** Accuracy cao chủ yếu do mất cân bằng lớp (99% BENIGN). "
        "Chỉ số quan trọng là **Recall / Precision / F1 của lớp bất thường** — "
        "cả 3 mô hình vẫn bỏ sót phần lớn luồng Bot, đúng như hạn chế nêu trong báo cáo."
    )

# ================================================================== TAB 3
with tab_method:
    b = bundle
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="sec"><span class="tick">▸</span> Quy trình pipeline</div>',
                    unsafe_allow_html=True)
        st.markdown(f"""
        1. **Dữ liệu**: CIC-IDS2017 — `Friday-WorkingHours-Morning.pcap_ISCX.csv` (191.033 luồng, 79 cột)
        2. **Làm sạch**: strip tên cột · thay ±inf bằng NaN · bỏ NaN ({len(b.get('zero_var_dropped', []))} cột hằng bị loại)
        3. **Nhãn**: Bot → 1, BENIGN → 0 (chỉ dùng khi đánh giá)
        4. **Chia tập**: 70/30 · `random_state=42` · stratify
        5. **Train one-class**: 30.000 mẫu BENIGN
        6. **Chuẩn hóa + giảm chiều**: StandardScaler → PCA 95% → **{b['n_pca_components']} thành phần**
        7. **Mô hình**: LOF (k=20) · One-Class SVM (RBF, nu=0.05) · Isolation Forest (100 cây)
        """)
    with c2:
        st.markdown('<div class="sec"><span class="tick">▸</span> Thông số mô hình đang chọn</div>',
                    unsafe_allow_html=True)
        st.json({
            "Mô hình": m_info["label"],
            "Tham số": m_info["params"],
            "Huấn luyện lúc": b["trained_at"],
            "PCA thành phần": b["n_pca_components"],
            "Phương sai bảo toàn": f"{b['pca_explained_variance']:.1%}",
        })

    st.markdown('<div class="sec"><span class="tick">▸</span> Hạn chế & lưu ý demo</div>',
                unsafe_allow_html=True)
    st.markdown(f"""
    - Anomaly score là **điểm lệch khỏi hồ sơ bình thường**, không phải xác suất tấn công.
    - Dữ liệu lịch sử (2017), môi trường mô phỏng; mô hình có thể bỏ sót hành vi bất thường
      có phân bố gần BENIGN.
    - Demo là **phân tích ngoại tuyến** — chưa phải hệ thống giám sát thời gian thực.
    - Cảnh báo bất thường mang tính **tham chiếu**, cần chuyên viên xác minh trước khi kết luận.
    """)

st.divider()
st.caption("Đồ án môn học — Ứng dụng học máy trong phát hiện bất thường trong lưu lượng mạng · "
           "Khoa CNTT, Trường ĐH Công Thương TP.HCM · Giảng viên: ThS. Hoàng Quốc Việt")
