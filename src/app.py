# -*- coding: utf-8 -*-
# Streamlit app: network anomaly detection demo (team pipeline, CICIDS2017).
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from theme import (AMBER, CYAN, CSS, EMERALD, RED,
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
        '<div class="readout">Mô hình học một lớp trên 30.000 luồng BENIGN, '
        "chuẩn hóa StandardScaler rồi PCA 95% phương sai. "
        "Nhãn gốc chỉ dùng để đối chiếu sau dự đoán.</div>",
        unsafe_allow_html=True,
    )

# load artifacts
try:
    bundle, scaler, pca, models = core.load_pipeline()
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

# scenario toggle: Bot (Friday-Morning pipeline) vs PortScan (Friday-Afternoon file)
scenario = st.sidebar.radio(
    "Kịch bản dữ liệu",
    ["bot", "portscan"],
    format_func=lambda v: "Botnet (Friday Morning)" if v == "bot"
    else "PortScan (Friday Afternoon)",
    index=0,
    disabled=False,
)
st.caption("Pipeline chấm điểm — áp dụng cho cả kịch bản demo và file CSV upload.")
if scenario != st.session_state.get("_scenario"):
    st.session_state["_scenario"] = scenario
bundle_ps, scaler_ps, pca_ps, models_ps = (None, None, None, None)
if scenario == "portscan":
    try:
        bundle_ps, scaler_ps, pca_ps, models_ps = core.load_pipeline("portscan")
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
bundle_active = bundle_ps if scenario == "portscan" else bundle
scaler_active = scaler_ps if scenario == "portscan" else scaler
pca_active = pca_ps if scenario == "portscan" else pca
models_active = models_ps if scenario == "portscan" else models
m_info = bundle_active["models"][model_key]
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
        if scenario == "portscan":
            ps_path = Path(core.DATA_DIR) / "demo_portscan.csv"
            if not ps_path.is_file():
                st.error("Thiếu data/demo_portscan.csv — chạy scripts/train_portscan.py")
                st.stop()
            raw = pd.read_csv(ps_path, low_memory=False)
            st.caption("Dữ liệu PortScan thật (CICIDS2017 Friday Afternoon): "
                       f"{len(raw):,} luồng — {int((raw['Label'] != 'BENIGN').sum()):,} luồng quét cổng.")
        else:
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
        # peek labels to warn when the file does not match the active pipeline
        lab_cols = [c for c in raw.columns if c.strip().lower() == "label"]
        if lab_cols:
            vals = set(raw[lab_cols[0]].dropna().astype(str).str.strip().unique())
            if "PortScan" in vals and scenario == "bot":
                st.warning("File này chứa nhãn PortScan (nguồn Friday Afternoon). "
                           "Chuyển 'Kịch bản dữ liệu' ở sidebar sang PortScan "
                           "để chấm bằng đúng pipeline.")
            elif "Bot" in vals and scenario == "portscan":
                st.warning("File này chứa nhãn Bot (nguồn Friday Morning). "
                           "Chuyển 'Kịch bản dữ liệu' ở sidebar về Botnet.")

    MAX_ROWS = 20000
    trunc_note = ""
    if len(raw) > MAX_ROWS:
        trunc_note = f", phân tích {MAX_ROWS:,} dòng đầu của {len(raw):,} dòng"
        raw = raw.head(MAX_ROWS)

    with st.spinner("Đang phân tích..."):
        X = core.clean_upload(raw, bundle_active)
        res = core.predict_all(X, scaler_active, pca_active, models_active,
                               model_key)
    scores, y_pred = res["scores"], res["pred"]
    y_true = core.parse_labels(raw, X)
    label_series = X.attrs.get("label")
    if label_series is None:
        for col in raw.columns:
            if col.strip().lower() == "label":
                label_series = raw[col].astype(str).str.strip()
                break

    # verdict card: label-aware status, big number, italic note
    n_total = len(y_pred)
    n_anom = int(y_pred.sum())
    rate = n_anom / max(n_total, 1)
    if y_true is not None:
        n_bot = int((y_true == 1).sum())
        n_flag_bot = int(((y_true == 1) & (y_pred == 1)).sum())
        n_flag_ben = n_anom - n_flag_bot
        rec = n_flag_bot / max(n_bot, 1)
        if n_flag_bot > 0:
            state = "st-alert" if rec >= 0.30 else "st-warn"
            status = "Phát hiện bất thường"
            desc = (f"Gắn cờ {n_anom:,}/{n_total:,} luồng ({rate:.1%}) theo "
                    f"{core.KEY_TO_LABEL[model_key]}{trunc_note}: trong đó "
                    f"{n_flag_bot}/{n_bot} luồng Bot thực (recall {rec:.1%}), "
                    f"{n_flag_ben} cảnh báo nhầm trên lưu lượng BENIGN. "
                    "Cảnh báo mang tính tham chiếu, cần kiểm tra bối cảnh trước khi kết luận.")
        elif n_anom > 0:
            state = "st-warn"
            status = "Chỉ có cảnh báo nhiễu"
            desc = (f"Gắn cờ {n_anom:,} luồng nhưng không trúng luồng Bot nào "
                    f"({n_bot} luồng Bot trong dữ liệu bị bỏ sót). Lưu ý: dữ liệu "
                    "khác ngày huấn luyện có thể tăng cảnh báo nhầm (domain shift) — "
                    "các luồng gắn cờ dưới đây đều có điểm cao, hãy đối chiếu đặc trưng "
                    "trước khi kết luận.")
        else:
            state = "st-ok"
            status = "Không phát hiện bất thường"
            desc = (f"Không luồng nào vượt ngưỡng bất thường trong {n_total:,} luồng "
                    f"({n_bot} luồng Bot thực đều bị bỏ sót).")
    else:
        if rate >= 0.15:
            state, status = "st-alert", "Nhiều luồng gắn cờ"
        elif rate >= 0.05:
            state, status = "st-warn", "Có luồng gắn cờ"
        else:
            state, status = "st-ok", "Lưu lượng ổn định"
        desc = (f"{n_anom:,}/{n_total:,} luồng được gắn cờ ({rate:.1%}) theo "
                f"{core.KEY_TO_LABEL[model_key]}{trunc_note}. File không có nhãn "
                "đối chiếu nên không xác định được đây là tấn công hay nhiễu — "
                "mô hình one-class giữ ngưỡng nền 5% (contamination); tỷ lệ gắn cờ "
                "cao hơn nhiều trên dữ liệu sạch cho thấy lệch phân phối (domain shift) "
                "giữa ngày nguồn và ngày huấn luyện.")
    st.markdown(verdict_card(state, f"{rate:.1%}", "luồng gắn cờ",
                             status, desc), unsafe_allow_html=True)

    st.markdown(metric_row([
        ("Tổng luồng", f"{n_total:,}"),
        ("Bình thường", f"{n_total - n_anom:,}"),
        ("Bất thường", f"{n_anom:,}"),
        ("Tỷ lệ cảnh báo", f"{rate:.1%}"),
        (("Thành phần PCA" if scenario == "bot" else "Chiều dữ liệu"),
         str(res["n_components"])),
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

    st.markdown('<div class="sec">Luồng bị gắn cờ bất thường</div>',
                unsafe_allow_html=True)
    show = raw.head(n_total).copy()
    show["anomaly_score"] = np.round(scores, 5)
    show["prediction"] = np.where(y_pred == 1, "Anomaly", "Benign")
    cols_first = ["anomaly_score", "prediction"]
    if label_series is not None:
        show["label_goc"] = label_series.to_numpy()
        cols_first.append("label_goc")
    other = [c for c in show.columns if c not in cols_first][:8]
    only_flag = st.checkbox("Chỉ hiện luồng bị gắn cờ Anomaly", value=True)
    pool = show[show["prediction"] == "Anomaly"] if only_flag else show
    top = pool.sort_values("anomaly_score", ascending=False).head(50)
    if top.empty:
        st.info("Không luồng nào bị gắn cờ — hiển thị 50 luồng có điểm cao nhất.")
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
