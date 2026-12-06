#!/usr/bin/env python3
"""Why is honest performance only ~0.60? Audit the model space."""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import BernoulliNB
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# their exact XGBoost configuration
XGB_PARAMS = dict(
    objective="binary:logistic", eval_metric="error",
    max_depth=3, eta=0.01, gamma=1,
    colsample_bytree=0.5, min_child_weight=1,
)
XGB_NROUNDS = 1000


def gain_rank(X: np.ndarray, y: np.ndarray, names: list[str], seed: int):
    """XGBoost Gain ranking, exactly as their feature-selection script does it."""
    d = xgb.DMatrix(X, label=y, feature_names=names)
    bst = xgb.train({**XGB_PARAMS, "seed": seed}, d, num_boost_round=XGB_NROUNDS,
                    verbose_eval=False)
    g = bst.get_score(importance_type="gain")
    s = pd.Series(g).sort_values(ascending=False)
    return s


def models(seed: int) -> dict:
    return {
        "NB": BernoulliNB(alpha=1.0),                      # e1071 laplace = 1
        "SVM": SVC(kernel="rbf", probability=True, random_state=seed),
        "NNET": MLPClassifier(hidden_layer_sizes=(10,), max_iter=200,
                              random_state=seed),
        "RF": RandomForestClassifier(n_estimators=500, random_state=seed,
                                     n_jobs=-1),
        "XGBoost": "xgb",
    }


def fit_auc(name, model, Xtr, ytr, Xte, yte, seed) -> float:
    if model == "xgb":
        dtr = xgb.DMatrix(Xtr, label=ytr)
        dte = xgb.DMatrix(Xte)
        bst = xgb.train({**XGB_PARAMS, "seed": seed}, dtr,
                        num_boost_round=XGB_NROUNDS, verbose_eval=False)
        p = bst.predict(dte)
    else:
        model.fit(Xtr, ytr)
        p = model.predict_proba(Xte)[:, 1]
    return roc_auc_score(yte, p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "structure_only_1063.csv")
    ap.add_argument("--splits", type=Path, default=ROOT / "splits" / "structure_only")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "diagnostics")
    ap.add_argument("--grid", type=int, nargs="+",
                    default=[20, 40, 60, 80, 100, 140, 200])
    ap.add_argument("--repeats", type=int, default=20)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data)
    feat_names = [c for c in df.columns if c.startswith("V")]
    X = df[feat_names].to_numpy(dtype=np.float32)
    y = df["endpoint"].to_numpy()
    ids = df["Mapping.ID"].to_numpy()
    idx = {m: i for i, m in enumerate(ids)}
    print(f"data: {X.shape}  positives {y.mean():.3f}")

    # ---------- diagnostics on the selection step -------------------------
    print("\n--- XGBoost Gain ranking diagnostics ---")
    full_rank = gain_rank(X, y, feat_names, seed=1)
    print(f"bits with nonzero Gain, full data: {len(full_rank)} / {len(feat_names)}")
    tot = full_rank.sum()
    for n in (10, 40, 100, 200):
        if len(full_rank) >= n:
            print(f"  top {n:3d} hold {100 * full_rank.iloc[:n].sum() / tot:5.1f}% of total Gain")

    # ---------- the sweep --------------------------------------------------
    rows = []
    rank_sets = {"train": [], "full": []}
    full_top = {n: list(full_rank.index[:n]) for n in args.grid}

    for k in range(1, args.repeats + 1):
        tf = args.splits / f"repeat_{k}" / f"repeat_{k}-test_ids.csv"
        test_ids = set(pd.read_csv(tf)["Mapping.ID"])
        te_i = np.array([idx[m] for m in ids if m in test_ids])
        tr_i = np.array([idx[m] for m in ids if m not in test_ids])

        Xtr_all, ytr = X[tr_i], y[tr_i]
        Xte_all, yte = X[te_i], y[te_i]

        tr_rank = gain_rank(Xtr_all, ytr, feat_names, seed=k)
        rank_sets["train"].append(list(tr_rank.index[:40]))
        rank_sets["full"].append(full_top[40])

        name_to_col = {c: i for i, c in enumerate(feat_names)}

        for scope, ranking in (("train", tr_rank.index), ("full", full_rank.index)):
            for n in args.grid:
                cols = [name_to_col[c] for c in list(ranking[:n])]
                if not cols:
                    continue
                Xtr, Xte = Xtr_all[:, cols], Xte_all[:, cols]
                for mname, m in models(k).items():
                    auc = fit_auc(mname, m, Xtr, ytr, Xte, yte, k)
                    rows.append(dict(repeat=k, scope=scope, n_features=n,
                                     model=mname, auc=auc))

        # no selection at all: the ceiling of this representation
        for mname, m in models(k).items():
            auc = fit_auc(mname, m, Xtr_all, ytr, Xte_all, yte, k)
            rows.append(dict(repeat=k, scope="none", n_features=len(feat_names),
                             model=mname, auc=auc))

        print(f"repeat {k:2d} done")

    res = pd.DataFrame(rows)
    res.to_csv(args.out / "sweep_raw.csv", index=False)

    # ---------- feature-set stability ------------------------------------
    print("\n--- stability of the top-40 set across repeats ---")
    tr_sets = [set(s) for s in rank_sets["train"]]
    jac = [len(a & b) / len(a | b) for i, a in enumerate(tr_sets)
           for b in tr_sets[i + 1:]]
    print(f"mean pairwise Jaccard, training-fold selection: {np.mean(jac):.3f}")
    core = set.intersection(*tr_sets)
    union = set.union(*tr_sets)
    print(f"bits chosen in ALL 20 repeats: {len(core)}   "
          f"bits chosen in at least one: {len(union)}")
    overlap_with_full = np.mean([len(s & set(full_top[40])) / 40 for s in tr_sets])
    print(f"mean overlap with the full-data top-40: {overlap_with_full:.2f}")

    # ---------- summary table --------------------------------------------
    piv = (res.groupby(["scope", "n_features", "model"])
              .auc.agg(["mean", "std"]).reset_index())
    piv["auc"] = piv.apply(lambda r: f"{r['mean']:.3f}+/-{r['std']:.3f}", axis=1)
    piv.to_csv(args.out / "sweep_summary.csv", index=False)

    for scope, title in (("none", "NO FEATURE SELECTION (all 1024 bits)"),
                         ("train", "SELECTION INSIDE TRAINING FOLD (honest)"),
                         ("full", "SELECTION ON ALL 1063 COMPOUNDS")):
        sub = piv[piv.scope == scope]
        if sub.empty:
            continue
        print(f"\n=== {title} ===")
        t = sub.pivot(index="n_features", columns="model", values="mean")
        t = t[[c for c in ["NB", "SVM", "NNET", "RF", "XGBoost"] if c in t.columns]]
        print(t.round(3).to_string())

    best = (res[res.scope != "full"].groupby(["scope", "model", "n_features"])
                .auc.mean().reset_index().sort_values("auc", ascending=False))
    print("\n--- best honest configurations ---")
    print(best.head(10).round(3).to_string(index=False))

    print(f"\nwrote sweep_raw.csv and sweep_summary.csv to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
