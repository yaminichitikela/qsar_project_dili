#!/usr/bin/env python3
"""One scorer for every model family in the EHP-2026 DILI comparison."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef, roc_auc_score, roc_curve


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """pROC::coords(roc, 'best') -- maximise sens + spec, lowest threshold on ties."""
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    best = np.flatnonzero(j == j.max())
    return float(thr[best[-1]])  # roc_curve returns thresholds descending


def confusion(y: np.ndarray, yhat: np.ndarray) -> tuple[int, int, int, int]:
    tp = int(((y == 1) & (yhat == 1)).sum())
    tn = int(((y == 0) & (yhat == 0)).sum())
    fp = int(((y == 0) & (yhat == 1)).sum())
    fn = int(((y == 1) & (yhat == 0)).sum())
    return tp, tn, fp, fn


def metrics_at(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    yhat = (p >= thr).astype(int)
    tp, tn, fp, fn = confusion(y, yhat)
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else 0.0,
        "acc": (tp + tn) / len(y),
        "ba": 0.5 * (sens + spec),
        "mcc": float(matthews_corrcoef(y, yhat)),
        "sens": sens,
        "spec": spec,
        "thr": thr,
    }


def score_run(prob_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows_a, rows_b = [], []

    test_files = sorted(prob_dir.glob("repeat_*_test.csv"))
    if not test_files:
        sys.exit(f"no repeat_*_test.csv found in {prob_dir}")

    for tf in test_files:
        k = int(tf.name.split("_")[1])
        te = pd.read_csv(tf)
        y, p = te["y"].to_numpy(), te["p"].to_numpy(dtype=float)

        # ---------------- Column A: faithful ----------------
        m = metrics_at(y, p, youden_threshold(y, p))          # A1, A4 (see note)
        if m["auc"] < 0.5:                                     # A2
            m["auc"] = 1 - m["auc"]
            m["acc"] = 1 - m["acc"]
            m["ba"] = 1 - m["ba"]
            m["mcc"] = abs(m["mcc"])
        rows_a.append({"repeat": k, **m})

        # ---------------- Column B: clean -------------------
        of = prob_dir / f"repeat_{k:02d}_trainoob.csv"
        if of.exists():
            tr = pd.read_csv(of)
            thr = youden_threshold(tr["y"].to_numpy(), tr["p"].to_numpy(dtype=float))
            src = "train-oob"
        else:
            thr, src = 0.5, "fixed-0.5"
        mb = metrics_at(y, p, thr)                             # B1, B2
        rows_b.append({"repeat": k, **mb, "thr_source": src})

    return pd.DataFrame(rows_a), pd.DataFrame(rows_b)


def summarize(df: pd.DataFrame, drop_zero_auc: bool, label: str) -> dict:
    used = df[df["auc"] != 0] if drop_zero_auc else df       # A3 vs B3
    out = {"column": label, "n_repeats": len(used)}
    for m in ("auc", "ba", "mcc", "acc", "sens", "spec"):
        out[m] = f"{used[m].mean():.3f}+/-{used[m].std(ddof=1):.3f}"
        out[f"{m}_mean"] = round(float(used[m].mean()), 4)
        out[f"{m}_sd"] = round(float(used[m].std(ddof=1)), 4)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("prob_dir", type=Path)
    ap.add_argument("--label", default=None, help="model name for the output table")
    ap.add_argument("--target", type=float, default=None,
                    help="published AUC-ROC to compare Column A against")
    args = ap.parse_args()

    name = args.label or args.prob_dir.name
    a, b = score_run(args.prob_dir)

    sa = summarize(a, drop_zero_auc=True, label="A (faithful)")
    sb = summarize(b, drop_zero_auc=False, label="B (clean)")

    print(f"\n=== {name} :: {args.prob_dir} ===\n")
    print(f"{'':16} {'n':>3}  {'AUC-ROC':>12} {'BA':>12} {'MCC':>12}")
    for s in (sa, sb):
        print(f"{s['column']:16} {s['n_repeats']:>3}  "
              f"{s['auc']:>12} {s['ba']:>12} {s['mcc']:>12}")

    print(f"\nper-repeat threshold, Column B: {b['thr_source'].iloc[0]} "
          f"(mean {b['thr'].mean():.3f}, range {b['thr'].min():.3f}-{b['thr'].max():.3f})")
    print(f"Column A test-set Youden threshold: mean {a['thr'].mean():.3f}")
    print(f"BA inflation from test-set thresholding: "
          f"{sa['ba_mean'] - sb['ba_mean']:+.3f}")

    if args.target is not None:
        d = sa["auc_mean"] - args.target
        verdict = ("REPRODUCED" if abs(d) <= 0.02
                   else "CLOSE" if abs(d) <= 0.04 else "*** MISMATCH ***")
        print(f"\npublished AUC-ROC      {args.target:.2f}")
        print(f"Column A reproduction  {sa['auc_mean']:.3f}  "
              f"(delta {d:+.3f})  {verdict}")

    out_dir = args.prob_dir
    a.to_csv(out_dir / "per_repeat_columnA.csv", index=False)
    b.to_csv(out_dir / "per_repeat_columnB.csv", index=False)
    pd.DataFrame([{"model": name, **sa}, {"model": name, **sb}]).to_csv(
        out_dir / "summary.csv", index=False)
    print(f"\nwrote per_repeat_columnA.csv, per_repeat_columnB.csv, summary.csv "
          f"to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
