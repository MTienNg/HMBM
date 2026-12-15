# -*- coding: utf-8 -*-
# Streamlit app: network anomaly detection demo (team pipeline, CICIDS2017).
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from theme import (AMBER, CYAN, CSS, EMERALD, GRAY, RED,
                   metric_row, verdict_card)  # noqa: E402
import core  # noqa: E402

st.set_page_config(
    page_title="Network Anomaly Detection",
    page_icon="shield",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CSS, unsafe_allow_html=True)

# sidebar: model picker
with st.sidebar:
    st.markdown(
        """
        <div style="margin-bottom:10px">
          <div class="brand-title">Anomaly Detection</div>
          <div class="brand-sub">Flow-based · CIC-IDS2017</div>
        </div>""",
        unsafe_allow_html=True,
    )
    st.divider()
    model_key = st.radio(
        "Detection model",
        ["lof", "svm", "if"],
        format_func=lambda k: core.KEY_TO_LABEL[k],
        index=2,
        captions=[
            "k=20, contamination 0.05",
            "RBF, nu=0.05",
            "100 trees, contamination 0.05",
        ],
    )
    st.divider()
    st.markdown(
        '<div class="readout">Trained one-class on 30,000 BENIGN flows. '
        "StandardScaler then PCA (95% variance). "
        "Ground-truth labels are used only for scoring after prediction."
        "</div>",
        unsafe_allow_html=True,
    )

# load artifacts
try:
    bundle, scaler, pca, models = core.load_pipeline()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

m_info = bundle["models"][model_key]
curves = bundle.get("curves", {}).get(model_key, {})

# top bar: brand left, active model right
st.markdown(
    f"""
    <div class="app-header">
      <div>
        <div class="brand-title">Network Anomaly Detection</div>
        <div class="brand-sub">Unsupervised · One-class · Flow-based</div>
      </div>
      <div style="margin-left:auto;text-align:right">
        <div class="readout"><b>{core.KEY_TO_LABEL[model_key]}</b></div>
        <div class="brand-sub" style="letter-spacing:0.2em">{model_key}</div>
      </div>
    </div>""",
    unsafe_allow_html=True,
)

tab_analysis, tab_eval, tab_method = st.tabs(
    ["Phân tích lưu lượng", "Kết quả thực nghiệm", "Phương pháp"])

# tab 1: live analysis
with tab_analysis:
    src = st.radio("Nguồn dữ liệu", ["Kịch bản demo", "Tải CSV lên"],
                   horizontal=True)
    if src == "Kịch bản demo":
        scen_map = {
            "demo_mixed.csv": "Hỗn hợp: 4.000 BENIGN + 600 Bot",
            "demo_benign.csv": "Toàn BENIGN (1.000 luồng)",
            "demo_bot.csv": "Toàn Bot (600 luồng)",
        }
        scen = st.selectbox("Kịch bản", list(scen_map),
                            format_func=scen_map.get)
        raw = core.load_demo_csv(scen)
    else:
        up = st.file_uploader(
            "CSV luồng mạng theo định dạng CICIDS2017 (cột Label để đối chiếu)",
            type=["csv"])
        if up is None:
            st.info("Tải lên CSV CICIDS2017, ví dụ "
                    "Friday-WorkingHours-Morning.pcap_ISCX.csv.")
            st.stop()
        raw = pd.read_csv(up, low_memory=False)

    MAX_ROWS = 20000
    trunc_note = ""
    if len(raw) > MAX_ROWS:
        trunc_note = f", phân tích {MAX_ROWS:,} dòng đầu của {len(raw):,} dòng"
        raw = raw.head(MAX_ROWS)

    with st.spinner("Đang phân tích..."):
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

    # verdict card: big number, status right, italic note
    n_total = len(y_pred)
    n_anom = int(y_pred.sum())
    rate = n_anom / max(n_total, 1)
    state = "st-alert" if rate > 0.10 else "st-ok"
    status = "Phát hiện bất thường" if rate > 0.10 else "Lưu lượng ổn định"
    desc = (f"{n_anom:,}/{n_total:,} luồng được gắn cờ bất thường "
            f"({rate:.1%}) theo {core.KEY_TO_LABEL[model_key]}{trunc_note}. "
            "Cảnh báo mang tính tham chiếu, cần kiểm tra bối cảnh trước khi kết luận.")
    st.markdown(verdict_card(state, f"{rate:.1%}", "luồng bất thường",
                             status, desc), unsafe_allow_html=True)

    st.markdown(metric_row([
        ("Tổng luồng", f"{n_total:,}", CYAN),
        ("Bình thường", f"{n_total - n_anom:,}", EMERALD),
        ("Bất thường", f"{n_anom:,}", RED),
        ("Tỷ lệ cảnh báo", f"{rate:.1%}", AMBER),
        ("Thành phần PCA", str(res["n_components"]), GRAY),
    ]), unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="sec">Kết quả phân loại</div>',
                    unsafe_allow_html=True)
        counts = pd.DataFrame(
            {"Số luồng": [n_total - n_anom, n_anom]},
            index=["Benign", "Anomaly"])
        st.bar_chart(counts, color=CYAN)
    with c2:
        st.markdown('<div class="sec">Phân bố anomaly score</div>',
                    unsafe_allow_html=True)
        hist_vals, hist_edges = np.histogram(scores, bins=30)
        centers = (hist_edges[:-1] + hist_edges[1:]) / 2
        st.bar_chart(pd.DataFrame({"Số luồng": hist_vals},
                                  index=np.round(centers, 4)), color=CYAN)

    if y_true is not None:
        st.markdown('<div class="sec">Đối chiếu nhãn gốc</div>',
                    unsafe_allow_html=True)
        m = core.metrics_from_labels(y_true.to_numpy(), y_pred)
        stm = pd.DataFrame({
            "Chỉ số": ["Accuracy", "Precision (lớp bất thường)",
                       "Recall (lớp bất thường)", "F1-score",
                       "TP", "TN", "FP", "FN"],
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
                columns=["Dự đoán BENIGN", "Dự đoán Bất thường"])
            st.bar_chart(cm, stack=True, color=[EMERALD, RED], horizontal=True)

    st.markdown('<div class="sec">Luồng có điểm bất thường cao nhất</div>',
                unsafe_allow_html=True)
    show = raw.head(n_total).copy()
    show["anomaly_score"] = np.round(scores, 5)
    show["prediction"] = np.where(y_pred == 1, "Anomaly", "Benign")
    cols_first = ["anomaly_score", "prediction"]
    if label_series is not None:
        show["label_goc"] = label_series.to_numpy()
        cols_first.append("label_goc")
    other = [c for c in show.columns if c not in cols_first][:8]
    top = show.sort_values("anomaly_score", ascending=False).head(50)
    st.dataframe(top[cols_first + other], width="stretch", height=320)

    st.download_button(
        "Tải kết quả CSV",
        data=show.to_csv(index=False).encode("utf-8-sig"),
        file_name="anomaly_results.csv",
        mime="text/csv",
    )

# tab 2: test-set results
with tab_eval:
    st.markdown('<div class="sec">Kết quả trên tập kiểm thử 57.274 mẫu '
                "(56.687 BENIGN / 587 Bot)</div>", unsafe_allow_html=True)
    st.caption("Chạy thật với random_state=42 theo đúng pipeline nhóm; "
               "LOF và One-Class SVM khớp từng con số trong báo cáo.")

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

    st.markdown('<div class="sec">So sánh Recall và F1 lớp bất thường</div>',
                unsafe_allow_html=True)
    comp = pd.DataFrame(
        {core.KEY_TO_LABEL[k]: [bundle["models"][k]["recall"],
                                bundle["models"][k]["f1"]]
         for k in core.MODEL_KEYS},
        index=["Recall", "F1"])
    st.bar_chart(comp, horizontal=True)

    st.markdown('<div class="sec">Confusion matrix ba mô hình</div>',
                unsafe_allow_html=True)
    cm_cols = st.columns(3)
    for col, k in zip(cm_cols, core.MODEL_KEYS):
        mi = bundle["models"][k]
        with col:
            st.caption(f"**{core.KEY_TO_LABEL[k]}**")
            cm = pd.DataFrame(
                [[mi["TN"], mi["FP"]], [mi["FN"], mi["TP"]]],
                index=["Thực tế BENIGN", "Thực tế Bot"],
                columns=["Dự đoán BENIGN", "Dự đoán Bot"])
            st.bar_chart(cm, stack=True, color=[EMERALD, RED], horizontal=True)

    st.markdown('<div class="sec">Đường cong ROC và Precision-Recall</div>',
                unsafe_allow_html=True)
    if curves:
        roc_df = pd.DataFrame({"TPR (Recall)": curves["tpr"], "FPR": curves["fpr"]}
                              ).set_index("FPR")
        pr_df = pd.DataFrame({"Precision": curves["precision"],
                              "Recall": curves["recall"]}).set_index("Recall")
        c1, c2 = st.columns(2)
        with c1:
            st.caption(f"ROC — AUC = {curves['roc_auc']:.4f}, "
                       f"{core.KEY_TO_LABEL[model_key]}")
            st.line_chart(roc_df, color=CYAN)
        with c2:
            st.caption(f"Precision-Recall — AP = {curves['pr_auc']:.4f}, "
                       f"{core.KEY_TO_LABEL[model_key]}")
            st.line_chart(pr_df, color=AMBER)

    st.markdown('<div class="sec">Cách đọc kết quả</div>', unsafe_allow_html=True)
    st.markdown(
        "Accuracy cao ở cả ba mô hình chủ yếu do mất cân bằng lớp (99% BENIGN). "
        "Chỉ số đáng tin là Recall, Precision và F1 trên lớp bất thường: "
        "cả ba mô hình vẫn bỏ sót phần lớn luồng Bot, đúng như hạn chế "
        "đã nêu trong báo cáo."
    )

# tab 3: method
with tab_method:
    b = bundle
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="sec">Quy trình</div>', unsafe_allow_html=True)
        st.markdown(f"""
        1. Dữ liệu CIC-IDS2017, tệp `Friday-WorkingHours-Morning.pcap_ISCX.csv`
           (191.033 luồng, 79 cột).
        2. Làm sạch: chuẩn hóa tên cột, thay ±inf bằng NaN, bỏ dòng khuyết;
           {len(b.get("zero_var_dropped", []))} cột hằng bị loại, còn 67 đặc trưng.
        3. Nhãn Bot = 1, BENIGN = 0, chỉ dùng khi đánh giá.
        4. Chia tập 70/30, `random_state=42`, stratify.
        5. Huấn luyện một lớp trên 30.000 mẫu BENIGN.
        6. StandardScaler rồi PCA 95% phương sai, còn
           **{b['n_pca_components']} thành phần**.
        7. Ba mô hình: LOF (k=20), One-Class SVM (RBF, nu=0.05),
           Isolation Forest (100 cây).
        """)
    with c2:
        st.markdown('<div class="sec">Mô hình đang chọn</div>',
                    unsafe_allow_html=True)
        st.json({
            "Mô hình": m_info["label"],
            "Tham số": m_info["params"],
            "Huấn luyện lúc": b["trained_at"],
            "PCA thành phần": b["n_pca_components"],
            "Phương sai bảo toàn": f"{b['pca_explained_variance']:.1%}",
        })

    st.markdown('<div class="sec">Hạn chế</div>', unsafe_allow_html=True)
    st.markdown("""
    - Anomaly score là điểm lệch khỏi hồ sơ bình thường, không phải xác suất tấn công.
    - Dữ liệu 2017 thu trong môi trường mô phỏng; hành vi bất thường gần BENIGN có thể bị bỏ sót.
    - Demo chạy ngoại tuyến trên dữ liệu tĩnh, chưa phải giám sát thời gian thực.
    - Cảnh báo cần chuyên viên đối chiếu bối cảnh trước khi kết luận.
    """)

st.divider()
st.caption("Đồ án môn học — Ứng dụng học máy trong phát hiện bất thường trong "
           "lưu lượng mạng. Khoa CNTT, Trường ĐH Công Thương TP.HCM. "
           "Giảng viên: ThS. Hoàng Quốc Việt.")
