# -*- coding: utf-8 -*-
# Inference core: model loading, input normalization, prediction, metrics.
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


@lru_cache(maxsize=8)
def _load(name: str):
    return joblib.load(MODELS_DIR / f"{name}.joblib")


def load_pipeline(variant: str = "bot"):
    # returns (bundle, scaler, pca_or_None, {key: model}); pca None when unused
    bundle = load_bundle(variant)
    scaler = _load("ps_scaler" if variant == "portscan" else "scaler")
    pca = None
    if bundle.get("n_pca_components", 0):
        pca = _load("pca")
    models = {k: _load(("ps_" if variant == "portscan" else "") + k)
              for k in MODEL_KEYS}
    return bundle, scaler, pca, models


@lru_cache(maxsize=2)
def load_bundle(variant: str = "bot") -> dict:
    name = "bundle_portscan.json" if variant == "portscan" else "bundle.json"
    path = MODELS_DIR / name
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu models/{name} — chạy scripts/train_*.py")
    return json.loads(path.read_text(encoding="utf-8"))


def clean_upload(df: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    # normalize an uploaded CSV to the 67 training features (no row drop)
    df = df.copy()
    df.columns = df.columns.str.strip()

    feats = list(bundle["features"])
    medians = bundle.get("impute_medians", {})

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
    # pass the DataFrame as-is: the scaler was fitted with feature names
    Xu = X.clip(lower=0)
    if pca is None:
        Xs = np.log1p(Xu)
        Xs = scaler.transform(Xs)
    else:
        Xs = pca.transform(scaler.transform(Xu))
    model = models[key]
    pred_raw = model.predict(Xs)  # -1 anomaly, 1 normal
    scores = -model.decision_function(Xs)  # higher = more anomalous
    return {
        "scores": scores,
        "pred": (pred_raw == -1).astype(int),
        "n_components": int(Xs.shape[1]),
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


def parse_labels(raw: pd.DataFrame, X: pd.DataFrame):
    # map ground-truth labels to 0/1 (BENIGN=0, else 1); None when no Label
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
