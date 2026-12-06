"""
Rebuild the mitochondrial-toxicity (AID 720635) classical models for the demo.

Reproduces the data prep, split and best hyperparameters from
qsar_prediction/mito/qsar_mito.ipynb, then saves the fitted models plus the
training fingerprints (for the applicability-domain check) into ../models/.

Run from the website/ folder:
    python training/build_models.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, f1_score,
                             matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import SVC
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from featurize import ecfp4  # noqa: E402

RDLogger.DisableLog("rdApp.*")
SEED = 42
MITO = ROOT.parent / "qsar_prediction" / "mito"
OUT = ROOT / "models"
OUT.mkdir(exist_ok=True)

# ── Load, canonicalise, deduplicate (notebook cells 3-4) ──────────────────────
df = pd.read_excel(MITO / "AID_720635_cleaned.xlsx",
                   usecols=["PUBCHEM_CID", "PUBCHEM_EXT_DATASOURCE_SMILES",
                            "PUBCHEM_ACTIVITY_SCORE", "PUBCHEM_ACTIVITY_OUTCOME"])


def canonicalize(smi):
    try:
        mol = Chem.MolFromSmiles(str(smi))
        return Chem.MolToSmiles(mol) if mol else None
    except Exception:
        return None


df["csmi"] = df["PUBCHEM_EXT_DATASOURCE_SMILES"].apply(canonicalize)
df = df.dropna(subset=["csmi"]).drop_duplicates("csmi", keep="first").reset_index(drop=True)

# ── Labels: active if score >= 40, inactive if 0, else drop (cell 5) ─────────
df["label"] = df["PUBCHEM_ACTIVITY_SCORE"].apply(
    lambda s: 1 if s >= 40 else (0 if s == 0 else np.nan))
df = df.dropna(subset=["label"]).copy()
df["label"] = df["label"].astype(int)

# ── ECFP4 2048-bit fingerprints (cell 7) ─────────────────────────────────────
fps = df["csmi"].apply(ecfp4)
valid = fps.notna()
df, fps = df[valid].reset_index(drop=True), fps[valid]
X = np.vstack(fps.values)
y = df["label"].values
print(f"Compounds: {len(y):,}  active={y.sum():,}  inactive={(y == 0).sum():,}")

# ── 20% test split, then 80/20 train/val, then 1:1 downsampling (cells 11-14)
X_pool, X_test, y_pool, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED)
# Same call on row indices gives the identical partition, so we can recover
# the SMILES of the held-out test compounds.
_, idx_test = train_test_split(np.arange(len(y)), test_size=0.20, stratify=y, random_state=SEED)
df_test = df.iloc[idx_test][["PUBCHEM_CID", "csmi", "label"]].reset_index(drop=True)
assert np.array_equal(df_test["label"].values, y_test)
X_tr_raw, X_val, y_tr_raw, y_val = train_test_split(
    X_pool, y_pool, test_size=0.20, stratify=y_pool, random_state=SEED)

act = np.where(y_tr_raw == 1)[0]
ina = np.where(y_tr_raw == 0)[0]
rng = np.random.RandomState(SEED)
train_idx = np.concatenate([act, rng.choice(ina, size=len(act), replace=False)])
rng.shuffle(train_idx)
X_train, y_train = X_tr_raw[train_idx], y_tr_raw[train_idx]
print(f"Train (1:1): {len(y_train):,}   Val: {len(y_val):,}   Test: {len(y_test):,}")

# ── Best hyperparameters from the notebook's grid search (cells 22-24) ───────
rf = RandomForestClassifier(n_estimators=300, max_features="sqrt", min_samples_leaf=1,
                            max_depth=None, class_weight="balanced",
                            n_jobs=-1, random_state=SEED)
svm = SVC(C=10, gamma=0.01, kernel="rbf", class_weight="balanced",
          probability=True, random_state=SEED)
xgb = XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1,
                    subsample=0.8, colsample_bytree=0.8,
                    scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
                    eval_metric="logloss", n_jobs=-1, random_state=SEED, verbosity=0)

models = {"Random Forest": rf, "SVM": svm, "XGBoost": xgb}
probs = {}
for name, clf in models.items():
    clf.fit(X_train, y_train)
    probs[name] = clf.predict_proba(X_test)[:, 1]
probs["Consensus (RF+SVM+XGB)"] = np.mean([probs[n] for n in models], axis=0)

# ── Test-set metrics ─────────────────────────────────────────────────────────
metrics = {}
for name, p in probs.items():
    pred = (p >= 0.5).astype(int)
    metrics[name] = {
        "ROC-AUC": round(roc_auc_score(y_test, p), 4),
        "PR-AUC": round(average_precision_score(y_test, p), 4),
        "F1": round(f1_score(y_test, pred), 4),
        "MCC": round(matthews_corrcoef(y_test, pred), 4),
    }
    print(f"{name:24s} {metrics[name]}")

# ── Check against the probabilities saved by the original notebook ───────────
saved = np.load(MITO / "mito_classical_probs_test.npy", allow_pickle=True).item()
y_saved = np.load(MITO / "mito_y_test.npy")
print(f"\nSame test labels as notebook: {np.array_equal(y_saved, y_test)}")
for name in models:
    r = np.corrcoef(saved[name], probs[name])[0, 1]
    print(f"  {name:14s} corr with notebook = {r:.4f}   "
          f"max |diff| = {np.abs(saved[name] - probs[name]).max():.4f}")

# ── Applicability domain: mean 5-NN Jaccard distance (cell 36) ───────────────
X_train_bool = X_train.astype(bool)
nn = NearestNeighbors(n_neighbors=5, metric="jaccard").fit(X_train_bool)
d_tr = nn.kneighbors(X_train_bool)[0].mean(axis=1)
ad_threshold = float(d_tr.mean() + 1.5 * d_tr.std())
print(f"AD threshold: {ad_threshold:.4f}")

# ── Save ─────────────────────────────────────────────────────────────────────
joblib.dump(rf, OUT / "rf.joblib", compress=3)
joblib.dump(svm, OUT / "svm.joblib", compress=3)
xgb.save_model(OUT / "xgb.json")
np.save(OUT / "train_fps_packed.npy", np.packbits(X_train_bool, axis=1))
df_test.assign(consensus_prob=probs["Consensus (RF+SVM+XGB)"].round(4)) \
       .rename(columns={"PUBCHEM_CID": "cid", "csmi": "smiles"}) \
       .to_csv(ROOT / "data" / "test_set.csv", index=False)
(OUT / "meta.json").write_text(json.dumps({
    "assay": "PubChem AID 720635 (mitochondrial membrane potential, HepG2)",
    "n_train": int(len(y_train)), "n_val": int(len(y_val)), "n_test": int(len(y_test)),
    "ad_threshold": ad_threshold,
    "test_metrics": metrics,
}, indent=2))
print(f"Saved models to {OUT}")
