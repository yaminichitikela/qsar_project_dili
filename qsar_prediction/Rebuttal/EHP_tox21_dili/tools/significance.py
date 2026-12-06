"""Significance of the rung E margins over the EHP paper's published values."""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

MODELS8 = ["gcn", "gat", "gin", "sage", "mvgnn", "graphormer", "gps_lap", "gps_rwse"]
N_TOTAL = {"dili": 1063, "dict": 591}
ARM_ORDER = ["structure", "assay_new_structure", "assay_old_structure",
             "assay_new_only", "assay_old_only"]
PUB_S3 = {  # Table S3 best cell per (endpoint, arm)
    ("dili", "structure"): 0.73, ("dili", "assay_new_structure"): 0.74,
    ("dili", "assay_old_structure"): 0.74, ("dili", "assay_new_only"): 0.65,
    ("dili", "assay_old_only"): 0.62,
    ("dict", "structure"): 0.80, ("dict", "assay_new_structure"): 0.82,
    ("dict", "assay_old_structure"): 0.83, ("dict", "assay_new_only"): 0.69,
    ("dict", "assay_old_only"): 0.66}
PUB_S12 = {("dict", "SVM"): (0.81, 0.03), ("dict", "NNET"): (0.80, 0.02),
           ("dict", "RF"): (0.80, 0.03),
           ("dili", "SVM"): (0.73, 0.03), ("dili", "NNET"): (0.71, 0.03),
           ("dili", "RF"): (0.70, 0.02)}


def nb_correction(n_test: int, n_train: int, j: int) -> float:
    """Nadeau-Bengio variance inflation factor for j random resplits."""
    return 1.0 / j + n_test / n_train


def one_sample(vals, mu0, n_test, n_train):
    """Our j folds against a published constant, corrected and uncorrected."""
    v = np.asarray(vals, dtype=float)
    j = len(v)
    diff = v - mu0
    mean = diff.mean()
    sd = diff.std(ddof=1)
    t_plain = mean / (sd / np.sqrt(j))
    p_plain = 2 * stats.t.sf(abs(t_plain), df=j - 1)
    t_corr = mean / (sd * np.sqrt(nb_correction(n_test, n_train, j)))
    p_corr = 2 * stats.t.sf(abs(t_corr), df=j - 1)
    try:
        p_wil = stats.wilcoxon(diff).pvalue
    except ValueError:
        p_wil = np.nan
    return mean, sd, p_plain, p_corr, p_wil


def welch_from_summary(m1, s1, n1, m2, s2, n2):
    """Two-sample Welch t-test from means and sds (their S12 vs our folds)."""
    se = np.sqrt(s1**2 / n1 + s2**2 / n2)
    t = (m1 - m2) / se
    df = (s1**2 / n1 + s2**2 / n2) ** 2 / (
        (s1**2 / n1) ** 2 / (n1 - 1) + (s2**2 / n2) ** 2 / (n2 - 1))
    return t, 2 * stats.t.sf(abs(t), df=df), df


def fold_aucs(root: Path, ep: str, arm: str, repeats: int):
    """Per-fold AUC of the eight-model consensus."""
    dirs = {m: root / f"E_{ep}_{arm}_{m}" for m in MODELS8}
    if not all(d.is_dir() for d in dirs.values()):
        return None, None
    out, n_test = [], None
    for k in range(1, repeats + 1):
        frames = []
        for m in MODELS8:
            f = dirs[m] / f"repeat_{k:02d}_test.csv"
            if not f.exists():
                frames = []
                break
            frames.append(pd.read_csv(f).set_index("Mapping.ID")[["y", "p"]]
                          .rename(columns={"p": m}))
        if not frames:
            continue
        T = frames[0][["y"]].copy()
        for m, fr in zip(MODELS8, frames):
            T[m] = fr[m]
        T = T.dropna()
        out.append(roc_auc_score(T["y"].astype(int), T[MODELS8].mean(axis=1)))
        n_test = len(T)
    return np.array(out), n_test


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("results/rungE_paper"))
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()

    rows = []
    print("=" * 78)
    print("A. Against Table S3 (one-sample: their value treated as a constant)")
    print("=" * 78)
    print(f"{'ep':5s} {'arm':22s} {'ours':>7s} {'theirs':>7s} {'delta':>7s} "
          f"{'p(NB)':>9s} {'p(naive)':>9s} {'p(wilc)':>9s}")
    for ep in ("dili", "dict"):
        for arm in ARM_ORDER:
            v, n_test = fold_aucs(args.root, ep, arm, args.repeats)
            if v is None or len(v) < 3:
                continue
            mu0 = PUB_S3[(ep, arm)]
            n_train = N_TOTAL[ep] - n_test
            mean, sd, pp, pc, pw = one_sample(v, mu0, n_test, n_train)
            flag = "*" if pc < args.alpha else " "
            print(f"{ep.upper():5s} {arm:22s} {v.mean():7.3f} {mu0:7.3f} "
                  f"{mean:+7.3f} {pc:9.4f}{flag} {pp:9.4f} {pw:9.4f}")
            rows.append(dict(test="S3_one_sample", endpoint=ep, arm=arm,
                             ours=v.mean(), theirs=mu0, delta=mean,
                             p_nb=pc, p_naive=pp, p_wilcoxon=pw,
                             n_test=n_test, n_train=n_train, j=len(v)))

    print()
    print("=" * 78)
    print("B. Against Table S12 (two-sample Welch, using their reported sd)")
    print("   arm = Assay (new) + Structure; DICT 60 feats, DILI 160 feats")
    print("=" * 78)
    print(f"{'ep':5s} {'vs':6s} {'ours':>7s} {'theirs':>12s} {'delta':>7s} "
          f"{'t':>7s} {'p':>9s}")
    for ep in ("dili", "dict"):
        v, n_test = fold_aucs(args.root, ep, "assay_new_structure", args.repeats)
        if v is None:
            continue
        for model in ("SVM", "NNET", "RF"):
            m2, s2 = PUB_S12[(ep, model)]
            t, p, df = welch_from_summary(v.mean(), v.std(ddof=1), len(v),
                                          m2, s2, 20)
            flag = "*" if p < args.alpha else " "
            print(f"{ep.upper():5s} {model:6s} {v.mean():7.3f} "
                  f"{m2:7.2f}±{s2:.2f} {v.mean()-m2:+7.3f} {t:7.2f} {p:9.2e}{flag}")
            rows.append(dict(test="S12_welch", endpoint=ep, arm="assay_new_structure",
                             vs=model, ours=v.mean(), theirs=m2, theirs_sd=s2,
                             delta=v.mean() - m2, t=t, p_welch=p, j=len(v)))
    pd.DataFrame(rows).to_csv(args.root / "significance.csv", index=False)
    print(f"\nwrote {args.root / 'significance.csv'}")
    print("\n* = p < %.2f.  p(NB) is the Nadeau-Bengio corrected resampled "
          "t-test\n  and is the one to quote; p(naive) ignores the overlap "
          "between the 20\n  training sets and is shown only for contrast."
          % args.alpha)
    print("The Welch test in B does NOT carry the Nadeau-Bengio correction,\n"
          "  because their per-fold values are unavailable; it assumes their\n"
          "  20 repeats are independent, which they are not, so it too is\n"
          "  anti-conservative.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
