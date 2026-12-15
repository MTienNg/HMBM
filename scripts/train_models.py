# -*- coding: utf-8 -*-
"""
Huấn luyện & xuất 3 mô hình phát hiện bất thường (LOF, One-Class SVM, Isolation Forest)
cho web demo Streamlit.

Pipeline tái lập 1:1 từ code huấn luyện của nhóm (LOF.py / One_ClassSVM.py):
  - Đọc Friday-WorkingHours-Morning.pcap_ISCX.csv (CICIDS2017)
  - Strip tên cột, nhãn Bot -> 1, BENIGN -> 0
  - Bỏ inf/NaN, bỏ 'Fwd Header Length.1', bỏ 10 cột phương sai 0  -> 67 đặc trưng
  - train_test_split(test_size=0.3, random_state=42, stratify=y)
  - Lấy 30.000 mẫu BENIGN từ tập train -> StandardScaler -> PCA(0.95) -> 23 thành phần
  - Fit 3 mô hình trên dữ liệu BENIGN (học một lớp)

Kết quả thực nghiệm đã kiểm chứng khớp báo cáo:
  test = 57.274 mẫu (56.687 BENIGN / 587 Bot), PCA = 23 thành phần
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

# ---------------------------------------------------------------- đường dẫn
ROOT = Path(__file__).resolve().parents[1]          # .../Web
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

CANDIDATES = [
    ROOT.parent / "Train" / "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    ROOT / "data" / "Friday-WorkingHours-Morning.pcap_ISCX.csv",
]
try:
    CSV = next(p for p in CANDIDATES if p.is_file())
except StopIteration:
    raise SystemExit(
        "Không tìm thấy Friday-WorkingHours-Morning.pcap_ISCX.csv.\n"
        f"Đã tìm ở: {[str(p) for p in CANDIDATES]}\n"
        "Tải bộ CICIDS2017 (unb.ca/cic/datasets/ids-2017.html) và đặt CSV vào Web/data/."
    )

# ---------------------------------------------------------------- 1. Đọc & tiền xử lý
t0 = time.time()
df = pd.read_csv(CSV, low_memory=False)
df.columns = df.columns.str.strip()

df["Binary_Label"] = (df["Label"] == "Bot").astype(int)
df = df.drop(columns=["Label"])

df = df.replace([np.inf, -np.inf], np.nan).dropna()

if "Fwd Header Length.1" in df.columns:
    df = df.drop(columns=["Fwd Header Length.1"])

zero_var_cols = [c for c in df.columns if c != "Binary_Label" and df[c].nunique() <= 1]
df = df.drop(columns=zero_var_cols)

X = df.drop(columns=["Binary_Label"])
y = df["Binary_Label"]
FEATURES = list(X.columns)
print(f"Dữ liệu sạch: {X.shape[0]:,} dòng | {X.shape[1]} đặc trưng")
print(f"Phân bố lớp: BENIGN = {(y == 0).sum():,} | Bot = {(y == 1).sum():,}")

# ---------------------------------------------------------------- 2. Chia tập
X_train_all, X_test, y_train_all, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
X_train_benign = X_train_all[y_train_all == 0]
X_train_sub = X_train_benign.sample(n=30000, random_state=42)

# ---------------------------------------------------------------- 3. Scaler + PCA
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_sub)
X_test_scaled = scaler.transform(X_test)

pca = PCA(n_components=0.95, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)
n_components = pca.n_components_
print(f"PCA (95% phương sai): {n_components} thành phần")

# ---------------------------------------------------------------- 4. Huấn luyện 3 mô hình
models = {
    "lof": LocalOutlierFactor(n_neighbors=20, contamination=0.05, novelty=True, n_jobs=-1),
    "svm": OneClassSVM(kernel="rbf", gamma="scale", nu=0.05),
    # contamination=0.05 để nhất quán với LOF/OCSVM. Báo cáo nhóm ghi số liệu IF là
    # "mô phỏng minh họa" (có dấu *) nên web hiển thị kết quả chạy THẬT kèm ghi chú.
    "if": IsolationForest(n_estimators=100, contamination=0.05, random_state=42, n_jobs=-1),
}
bundle = {
    "schema": 1,
    "features": FEATURES,
    "zero_var_dropped": zero_var_cols,
    "n_pca_components": int(n_components),
    "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
    "train_rows": 30000,
    "test_rows": int(len(y_test)),
    "test_benign": int((y_test == 0).sum()),
    "test_bot": int((y_test == 1).sum()),
    "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "models": {},
    "curves": {},
}

for key, model in models.items():
    t = time.time()
    model.fit(X_train_pca)
    fit_s = time.time() - t
    t = time.time()
    pred_raw = model.predict(X_test_pca)          # -1 bất thường, 1 bình thường
    scores = -model.decision_function(X_test_pca)  # càng cao càng bất thường
    pred_s = time.time() - t
    y_pred = (pred_raw == -1).astype(int)

    tp = int(((y_test == 1) & (y_pred == 1)).sum())
    tn = int(((y_test == 0) & (y_pred == 0)).sum())
    fp = int(((y_test == 0) & (y_pred == 1)).sum())
    fn = int(((y_test == 1) & (y_pred == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    acc = (tp + tn) / (tp + tn + fp + fn)

    bundle["models"][key] = {
        "label": {"lof": "Local Outlier Factor", "svm": "One-Class SVM",
                  "if": "Isolation Forest"}[key],
        "params": {k: str(v) for k, v in model.get_params().items()},
        "accuracy": round(acc, 4), "precision": round(precision, 4),
        "recall": round(recall, 4), "f1": round(f1, 4),
        "TP": tp, "TN": tn, "FP": fp, "FN": fn,
        "fit_seconds": round(fit_s, 2), "predict_seconds": round(pred_s, 2),
    }

    # ----- ROC / PR curves + phân bố score (dùng cho tab Kết quả thực nghiệm) -----
    from sklearn.metrics import roc_curve, precision_recall_curve, \
        roc_auc_score, average_precision_score
    y_np = y_test.to_numpy()
    fpr, tpr, _ = roc_curve(y_np, scores)
    prec_c, rec_c, _ = precision_recall_curve(y_np, scores)
    idx = np.linspace(0, len(fpr) - 1, min(300, len(fpr))).astype(int)
    idxp = np.linspace(0, len(rec_c) - 1, min(300, len(rec_c))).astype(int)
    ben_idx = np.flatnonzero(y_np == 0)
    rng_s = np.random.default_rng(42)
    ben_s = rng_s.choice(ben_idx, size=min(3000, len(ben_idx)), replace=False)
    bot_s = np.flatnonzero(y_np == 1)
    sample_idx = np.concatenate([ben_s, bot_s])
    bundle["curves"][key] = {
        "roc_auc": round(float(roc_auc_score(y_np, scores)), 4),
        "pr_auc": round(float(average_precision_score(y_np, scores)), 4),
        "fpr": [round(float(v), 5) for v in fpr[idx]],
        "tpr": [round(float(v), 5) for v in tpr[idx]],
        "recall": [round(float(v), 5) for v in rec_c[idxp]],
        "precision": [round(float(v), 5) for v in prec_c[idxp]],
        "scores_sample": [round(float(scores[i]), 5) for i in sample_idx],
        "labels_sample": [int(y_np[i]) for i in sample_idx],
    }
    print(f"[{key}] acc={acc:.4f} prec={precision:.4f} rec={recall:.4f} "
          f"f1={f1:.4f} TP={tp} FN={fn} fit={fit_s:.2f}s")
    joblib.dump(model, MODELS_DIR / f"{key}.joblib", compress=3)

bundle["fit_seconds_total"] = round(time.time() - t0, 2)
# Median mỗi đặc trưng (tính trên 30k mẫu train) để web impute NaN/Inf khi upload
bundle["impute_medians"] = {c: float(v) for c, v in X_train_sub.median().items()}
joblib.dump(scaler, MODELS_DIR / "scaler.joblib", compress=3)
joblib.dump(pca, MODELS_DIR / "pca.joblib", compress=3)
(MODELS_DIR / "bundle.json").write_text(
    json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8"
)

# ---------------------------------------------------------------- 5. Xuất dữ liệu demo cho web
test_out = X_test.copy()
test_out["Label"] = y_test.map({0: "BENIGN", 1: "Bot"}).to_numpy()
test_out.to_csv(DATA_DIR / "test_set.csv", index=False, encoding="utf-8-sig")

rng = np.random.default_rng(42)
ben_pool = X_test[y_test == 0]
bot_pool = X_test[y_test == 1]

def sample(df_pool, n):
    n = min(n, len(df_pool))
    return df_pool.sample(n=n, random_state=42) if n else df_pool

def with_label(part, label):
    out = part.copy()
    out["Label"] = label
    return out

# Nhãn demo giữ trung thực theo nhãn gốc của tập test (BENIGN / Bot)
demo = pd.concat([
    with_label(sample(ben_pool, 4000), "BENIGN"),
    with_label(sample(bot_pool, 600), "Bot"),
], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
demo.to_csv(DATA_DIR / "demo_mixed.csv", index=False, encoding="utf-8-sig")
with_label(sample(ben_pool, 1000), "BENIGN").to_csv(DATA_DIR / "demo_benign.csv", index=False, encoding="utf-8-sig")
with_label(sample(bot_pool, 600), "Bot").to_csv(DATA_DIR / "demo_bot.csv", index=False, encoding="utf-8-sig")

print(f"\nXong trong {time.time() - t0:.1f}s -> {MODELS_DIR}")
print("bundle.json:", json.dumps(bundle["models"], indent=2, ensure_ascii=False)[:1200])
