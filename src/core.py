# -*- coding: utf-8 -*-
"""Nghiệp vụ: load mô hình, chuẩn hóa dữ liệu upload, suy luận, metrics.

Pipeline khớp 1:1 với scripts/train_models.py (tái lập từ code nhóm Nhom1):
strip cột -> nhãn Bot=1 -> bỏ inf/NaN -> bỏ 'Fwd Header Length.1' ->
bỏ cột phương sai 0 (theo danh sách bundle) -> StandardScaler -> PCA(23) -> mô hình.
"""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"

MODEL_KEYS = ["lof", "svm", "if"]
KEY_TO_LABEL = {
    "lof": "Local Outlier Factor",
    "svm": "One-Class SVM",
    "if": "Isolation Forest",
}


@lru_cache(maxsize=2)
def load_bundle() -> dict:
    path = MODELS_DIR / "bundle.json"
    if not path.is_file():
        raise FileNotFoundError(
            "Thiếu models/bundle.json — hãy chạy: python scripts/train_models.py")
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=8)
def _load(name: str):
    return joblib.load(MODELS_DIR / f"{name}.joblib")


def load_pipeline():
    """Trả về (bundle, scaler, pca, {key: model})."""
    bundle = load_bundle()
    scaler = _load("scaler")
    pca = _load("pca")
    models = {k: _load(k) for k in MODEL_KEYS}
    return bundle, scaler, pca, models


def clean_upload(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Chuẩn hóa CSV upload về đúng 67 đặc trưng mà mô hình expects.

    - strip tên cột, đổi nhãn ' Label' -> 'Label'
    - ép số, thay +-inf bằng NaN, impute bằng median tập train (không drop dòng,
      web demo cần trả kết quả cho từng dòng upload)
    - bổ sung cột thiếu bằng median; loại cột thừa (kể cả 10 cột zero-variance)
    """
    df = df.copy()
    df.columns = df.columns.str.strip()

    feats = list(bundle["features"])
    medians = bundle.get("impute_medians", {})

    # giữ cột Label nếu có (chỉ để đối chiếu)
    label_col = None
    if "Label" in df.columns:
        label_col = df["Label"].astype(str).str.strip()

    X = df.reindex(columns=feats)
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    for c in feats:
        X[c] = X[c].fillna(medians.get(c, 0.0))

    X.attrs["label"] = label_col
    return X


def predict_all(X: pd.DataFrame, scaler, pca, models: dict, key: str) -> dict:
    """Suy luận bằng một mô hình. Trả scores (cao = bất thường) & y_pred 0/1.

    X là DataFrame đúng thứ tự 67 cột của bundle — truyền thẳng DataFrame
    (scaler fit bằng DataFrame, numpy input sẽ gây UserWarning feature-names).
    """
    Xs = scaler.transform(X)
    Xp = pca.transform(Xs)
    model = models[key]
    pred_raw = model.predict(Xp)                    # -1 anomaly, 1 normal
    scores = -model.decision_function(Xp)           # càng cao càng bất thường
    return {
        "scores": scores,
        "pred": (pred_raw == -1).astype(int),
        "n_components": int(Xp.shape[1]),
    }


def metrics_from_labels(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "precision": precision, "recall": recall, "f1": f1, "accuracy": acc}


def parse_labels(raw: pd.DataFrame, X: pd.DataFrame) -> pd.Series:
    """Map nhãn gốc về 0/1 (BENIGN=0, còn lại = 1). Trả None nếu không có cột Label.

    Đọc từ raw (df gốc chưa reindex) để giữ đúng thứ tự dòng của CSV upload;
    dùng X.attrs['label'] khi clean_upload đã bắt được nhãn trước khi reindex.
    """
    lab = X.attrs.get("label")
    if lab is None:
        for col in raw.columns:
            if col.strip().lower() == "label":
                lab = raw[col].astype(str).str.strip()
                break
    if lab is None:
        return None
    return (~lab.str.lower().isin(["benign", "normal", "0"])).astype(int)


def load_demo_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / name, low_memory=False)
