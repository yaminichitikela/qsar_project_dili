#!/usr/bin/env python3
"""Emit per-repeat probabilities for their five classifiers, honestly scored."""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import BernoulliNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

XGB_PARAMS = dict(
    objective="binary:logistic", eval_metric="error",
    max_depth=3, eta=0.01, gamma=1,
    colsample_bytree=0.5, min_child_weight=1,
)
XGB_NROUNDS = 1000


def build(name: str, seed: int):
    if name == "NB":
        return BernoulliNB(alpha=1.0)
    if name == "SVM":
        return SVC(kernel="rbf", probability=True, random_state=seed)
    if name == "NNET":
        return MLPClassifier(hidden_layer_sizes=(10,), max_iter=200,
                             random_state=seed)
    if name == "RF":
        return RandomForestClassifier(n_estimators=500, random_state=seed,
                                      n_jobs=-1)
    if name == "XGBoost":
        return "xgb"
    raise ValueError(name)


def fit_predict(name, seed, Xtr, ytr, Xte) -> np.ndarray:
    m = build(name, seed)
    if m == "xgb":
        bst = xgb.train({**XGB_PARAMS, "seed": seed},
                        xgb.DMatrix(Xtr, label=ytr),
                        num_boost_round=XGB_NROUNDS, verbose_eval=False)
        return bst.predict(xgb.DMatrix(Xte))
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "structure_only_1063.csv")
    ap.add_argument("--splits", type=Path, default=ROOT / "splits" / "structure_only")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "structure_only")
    ap.add_argument("--models", nargs="+",
                    default=["NB", "SVM", "NNET", "RF", "XGBoost"])
    ap.add_argument("--inner-folds", type=int, default=5)
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    fn = [c for c in df.columns if c.startswith("V")]
    X = df[fn].to_numpy(dtype=np.float32)
    y = df["endpoint"].to_numpy()
    ids = df["Mapping.ID"].to_numpy()
    idx = {m: i for i, m in enumerate(ids)}
    print(f"data {X.shape}, all {len(fn)} bits, no feature selection")

    for name in args.models:
        out = args.out / f"classical_{name.lower()}"
        out.mkdir(parents=True, exist_ok=True)
        aucs = []
        for k in range(1, 21):
            tid = set(pd.read_csv(
                args.splits / f"repeat_{k}" / f"repeat_{k}-test_ids.csv")["Mapping.ID"])
            te = np.array([idx[m] for m in ids if m in tid])
            tr = np.array([idx[m] for m in ids if m not in tid])

            p_te = fit_predict(name, k, X[tr], y[tr], X[te])

            # out-of-fold predictions on the training rows only
            oof = np.zeros(len(tr))
            skf = StratifiedKFold(n_splits=args.inner_folds, shuffle=True,
                                  random_state=k)
            for a, b in skf.split(X[tr], y[tr]):
                oof[b] = fit_predict(name, k, X[tr][a], y[tr][a], X[tr][b])

            pd.DataFrame({"Mapping.ID": ids[te], "y": y[te], "p": p_te}).to_csv(
                out / f"repeat_{k:02d}_test.csv", index=False)
            pd.DataFrame({"Mapping.ID": ids[tr], "y": y[tr], "p": oof}).to_csv(
                out / f"repeat_{k:02d}_trainoob.csv", index=False)

            from sklearn.metrics import roc_auc_score
            aucs.append(roc_auc_score(y[te], p_te))
        print(f"{name:8} test AUC {np.mean(aucs):.3f} +/- {np.std(aucs, ddof=1):.3f}"
              f"   -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
