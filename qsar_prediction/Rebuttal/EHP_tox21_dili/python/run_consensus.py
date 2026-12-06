#!/usr/bin/env python3
"""Consensus over every model family, on the authors' own 20 splits."""
from __future__ import annotations

import argparse
import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def load(member_dir: Path, k: int, kind: str) -> pd.DataFrame:
    f = member_dir / f"repeat_{k:02d}_{kind}.csv"
    if not f.exists():
        return None
    return pd.read_csv(f).set_index("Mapping.ID")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path,
                    default=ROOT / "results" / "structure_only")
    ap.add_argument("--members", nargs="+", default=None,
                    help="subdirectory names; default = every one with probs")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--target", type=float, default=0.69)
    args = ap.parse_args()

    if args.members is None:
        args.members = sorted(
            d.name for d in args.root.iterdir()
            if d.is_dir() and (d / "repeat_01_test.csv").exists()
            and not d.name.startswith("consensus")
        )
    if args.out is None:
        args.out = args.root / "consensus"
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"members ({len(args.members)}): {', '.join(args.members)}\n")

    per_member_auc = {m: [] for m in args.members}
    rows, corrs = [], []

    for k in range(1, 21):
        te = {}
        oof = {}
        for m in args.members:
            t = load(args.root / m, k, "test")
            o = load(args.root / m, k, "trainoob")
            if t is None or o is None:
                continue
            te[m], oof[m] = t, o
        if len(te) < 2:
            continue

        names = sorted(te)
        common_te = sorted(set.intersection(*[set(te[m].index) for m in names]))
        common_oof = sorted(set.intersection(*[set(oof[m].index) for m in names]))

        Pte = np.column_stack([te[m].loc[common_te, "p"].to_numpy() for m in names])
        yte = te[names[0]].loc[common_te, "y"].to_numpy()
        Poof = np.column_stack([oof[m].loc[common_oof, "p"].to_numpy() for m in names])
        yoof = oof[names[0]].loc[common_oof, "y"].to_numpy()

        for i, m in enumerate(names):
            per_member_auc[m].append(roc_auc_score(yte, Pte[:, i]))

        # how decorrelated are the members? this caps the consensus gain
        cc = [stats.spearmanr(Pte[:, i], Pte[:, j]).statistic
              for i, j in itertools.combinations(range(len(names)), 2)]
        corrs.append(np.mean(cc))

        w = np.array([roc_auc_score(yoof, Poof[:, i]) for i in range(len(names))])
        w = np.clip(w - 0.5, 1e-6, None)        # weight by skill above chance
        w = w / w.sum()

        rk = np.column_stack([stats.rankdata(Pte[:, i]) / len(yte)
                              for i in range(len(names))])

        lr = LogisticRegression(max_iter=2000).fit(Poof, yoof)

        preds = {
            "mean": Pte.mean(axis=1),
            "auc_wt": Pte @ w,
            "rank": rk.mean(axis=1),
            "stack": lr.predict_proba(Pte)[:, 1],
        }
        for rule, p in preds.items():
            rows.append(dict(repeat=k, rule=rule, auc=roc_auc_score(yte, p)))

        # persist the auc-weighted consensus as a scorable member
        pd.DataFrame({"Mapping.ID": common_te, "y": yte,
                      "p": preds["auc_wt"]}).to_csv(
            args.out / f"repeat_{k:02d}_test.csv", index=False)
        pd.DataFrame({"Mapping.ID": common_oof, "y": yoof,
                      "p": Poof @ w}).to_csv(
            args.out / f"repeat_{k:02d}_trainoob.csv", index=False)

    res = pd.DataFrame(rows)
    res.to_csv(args.out / "consensus_per_repeat.csv", index=False)

    print("--- individual members, test AUC over 20 repeats ---")
    mem = pd.DataFrame([
        {"model": m, "mean": np.mean(v), "sd": np.std(v, ddof=1)}
        for m, v in per_member_auc.items() if v
    ]).sort_values("mean", ascending=False)
    for _, r in mem.iterrows():
        print(f"  {r['model']:22} {r['mean']:.3f} +/- {r['sd']:.3f}")
    best_single = mem.iloc[0]

    print(f"\nmean pairwise Spearman between members: {np.mean(corrs):.3f}")
    print("  (the closer to 1, the less a consensus can add)")

    print("\n--- consensus rules ---")
    summary = []
    for rule, g in res.groupby("rule"):
        a = g.sort_values("repeat").auc.to_numpy()
        base = np.array(per_member_auc[best_single["model"]])
        d = a - base
        w = stats.wilcoxon(a, base)
        summary.append(dict(
            rule=rule, auc_mean=a.mean(), auc_sd=a.std(ddof=1),
            delta_vs_best=d.mean(), wins=int((d > 0).sum()),
            wilcoxon_p=w.pvalue))
    s = pd.DataFrame(summary).sort_values("auc_mean", ascending=False)
    print(f"{'rule':10} {'AUC-ROC':>14}  {'vs best single':>15} {'wins':>6} {'p':>8}")
    for _, r in s.iterrows():
        print(f"{r['rule']:10} {r['auc_mean']:.3f}+/-{r['auc_sd']:.3f}  "
              f"{r['delta_vs_best']:>+15.4f} {r['wins']:>4}/20 "
              f"{r['wilcoxon_p']:>8.4f}")
    s.to_csv(args.out / "consensus_summary.csv", index=False)

    best = s.iloc[0]
    print(f"\nbest honest single model : {best_single['model']} "
          f"{best_single['mean']:.3f}")
    print(f"best consensus           : {best['rule']} {best['auc_mean']:.3f}")
    print(f"paper's published value  : {args.target:.2f}")
    print(f"consensus vs published   : {best['auc_mean'] - args.target:+.3f}")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
