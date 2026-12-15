# -*- coding: utf-8 -*-
# Train the portscan variant: log1p + RobustScaler, no PCA, threshold at q95.
# Rationale: flow features are heavily right-skewed; a robust transform keeps
# the portscan signal (tiny duration, huge packet rate) inside LOF's local density.
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from sklearn.svm import OneClassSVM

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
# friday_portscan.csv carries the PortScan label needed for this variant
CANDIDATES = [
    ROOT.parent / "Train" / "FlowGuard_V2_PortScan_Botnet" / "FlowGuard_V2" / "data" / "raw" / "friday_portscan.csv",
]
try:
    CSV = next(p for p in CANDIDATES if p.is_file())
except StopIteration:
    raise SystemExit(
        "friday_portscan.csv not found. "
        f"Searched: {[str(p) for p in CANDIDATES]}")

t0 = time.time()
df = pd.read_csv(CSV, low_memory=False)
df.columns = df.columns.str.strip()
df["Binary_Label"] = (df["Label"] != "BENIGN").astype(int)
df = df.drop(columns=["Label"]).replace([np.inf, -np.inf], np.nan).dropna()
if "Fwd Header Length.1" in df.columns:
    df = df.drop(columns=["Fwd Header Length.1"])

# reuse the 67-feature schema of the main pipeline (drop the same constant cols)
main_bundle = json.loads((MODELS_DIR / "bundle.json").read_text(encoding="utf-8"))
FEATS = main_bundle["features"]
MED = main_bundle["impute_medians"]
X = df.drop(columns=["Binary_Label"]).reindex(columns=FEATS)
X = X.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
for c in FEATS:
    X[c] = X[c].fillna(MED.get(c, 0.0))
X = X.clip(lower=0)
y = df["Binary_Label"].to_numpy()
print(f"clean data: {len(y):,} rows | BENIGN = {(y == 0).sum():,} | attack = {(y == 1).sum():,}")

# log1p then RobustScaler, fitted on BENIGN only
Xl = np.log1p(X)
rng = np.random.default_rng(42)
ben_idx = np.flatnonzero(y == 0)
train_idx = rng.choice(ben_idx, min(30000, len(ben_idx)), replace=False)
X_train = Xl.iloc[train_idx]

scaler = RobustScaler()
X_train_s = scaler.fit_transform(X_train)

# no PCA: 4 components at 95% variance compress away the portscan signal
models = {
    "lof": LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1),
    "if": IsolationForest(n_estimators=100, random_state=42, n_jobs=-1),
    "svm": OneClassSVM(kernel="rbf", gamma="scale", nu=0.05),
}
bundle_ps = {
    "schema": 1,
    "features": FEATS,
    "n_pca_components": 0,
    "train_rows": int(len(X_train)),
    "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "source_file": CSV.name,
    "models": {},
}
# sample for threshold calibration (BENIGN only) and evaluation (mixed)
ben_s = rng.choice(ben_idx, min(20000, len(ben_idx)), replace=False)
att_s = rng.choice(np.flatnonzero(y == 1), min(10000, int((y == 1).sum())), replace=False)

for key, model in models.items():
    t = time.time()
    model.fit(X_train_s)
    fit_s = time.time() - t
    sb = -model.decision_function(scaler.transform(Xl.iloc[ben_s]))
    sa = -model.decision_function(scaler.transform(Xl.iloc[att_s]))
    thr = float(np.quantile(sb, 0.95))  # 5% false-positive budget on BENIGN
    yb_pred = (sb >= thr).astype(int)
    ya_pred = (sa >= thr).astype(int)
    tp = int((ya_pred == 1).sum())
    fpr = float(yb_pred.mean())
    rec = tp / max(len(ya_pred), 1)
    bundle_ps["models"][key] = {
        "label": {"lof": "Local Outlier Factor", "svm": "One-Class SVM",
                  "if": "Isolation Forest"}[key],
        "params": {k: str(v) for k, v in model.get_params().items()},
        "threshold": round(thr, 6),
        "fpr_benign_calib": round(fpr, 4),
        "recall_attack_calib": round(rec, 4),
        "n_attack_calib": int(len(ya_pred)),
        "fit_seconds": round(fit_s, 2),
    }
    print(f"[{key}] thr={thr:.4f} FPR={fpr:.1%} recall={rec:.1%} fit={fit_s:.1f}s")
    joblib.dump(model, MODELS_DIR / f"ps_{key}.joblib", compress=3)

joblib.dump(scaler, MODELS_DIR / "ps_scaler.joblib", compress=3)
(MODELS_DIR / "bundle_portscan.json").write_text(
    json.dumps(bundle_ps, ensure_ascii=False, indent=2), encoding="utf-8")

# demo CSV: 20k BENIGN mixed with 10k PortScan flows, honest labels kept
lab = pd.Series(np.where(y == 1, "PortScan", "BENIGN"), index=X.index)
demo = X.loc[lab.sample(frac=1.0, random_state=42).index]
demo_ben = demo[lab == "BENIGN"]
demo_att = demo[lab == "PortScan"]
demo = pd.concat([demo_ben.sample(n=min(20000, len(demo_ben)), random_state=42),
                  demo_att.sample(n=min(10000, len(demo_att)), random_state=42)])
demo = demo.sample(frac=1.0, random_state=42)
demo_out = demo.copy()
demo_out["Label"] = lab.loc[demo.index]
demo_out.to_csv(DATA_DIR / "demo_portscan.csv", index=False, encoding="utf-8-sig")
print(f"demo_portscan.csv: {len(demo_out):,} rows ({int((demo_out['Label'] != 'BENIGN').sum()):,} PortScan)")
print(f"done in {time.time() - t0:.1f}s -> {MODELS_DIR}")
