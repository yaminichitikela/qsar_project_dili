"""Full metric set for the EHP comparison, in the manuscript's own columns.

Usage:
    python3 python/metrics_full.py --rung E
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ALL_MODELS = ["gcn", "gat", "gin", "sage", "mvgnn", "graphormer",
              "gps_lap", "gps_rwse"]
# gps_lap and gps_rwse are one architecture with different positional
# encodings; gps_rwse is dropped so GraphGPS is not weighted twice.
DEFAULT_DROP = ["gps_rwse"]
MODEL_RE = "|".join(sorted(ALL_MODELS, key=len, reverse=True))
TAG_RE = re.compile(rf"^(?P<rung>[ABCDE])_(?P<ep>dili|dict)_(?P<arm>.+?)"
                    rf"_(?P<model>{MODEL_RE})$")
ARM_ORDER = ["structure", "assay_new_structure", "assay_old_structure",
             "assay_new_only", "assay_old_only"]


def metrics(y, p, thr):
    """One test fold.  Returns the manuscript's columns."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pred = (p >= thr).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * prec * sens / (prec + sens)) if (prec + sens) else 0.0
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = 0.0 if den == 0 else (tp * tn - fp * fn) / den
    ba = np.nanmean([sens, spec])
    return dict(CPT=thr,
                Sensitivity=100 * sens, Specificity=100 * spec,
                CCR=100 * ba, **{"Bal-Acc": 100 * ba},
                **{"ROC-AUC": roc_auc_score(y, p),
                   "PR-AUC": average_precision_score(y, p)},
                MCC=mcc, F1=f1, Precision=prec,
                Accuracy=100 * (tp + tn) / max(len(y), 1),
                n_test=len(y), n_pos=int(y.sum()))


COLS = ["CPT", "Sensitivity", "Specificity", "CCR", "ROC-AUC", "PR-AUC",
        "MCC", "Bal-Acc", "F1", "Precision", "Accuracy"]


def summarise(per_repeat, **keys):
    d = pd.DataFrame(per_repeat)
    row = dict(keys, n_repeats=len(d),
               n_test=int(d.n_test.iloc[0]), n_pos=int(d.n_pos.iloc[0]))
    for c in COLS:
        row[c] = d[c].mean()
        row[c + "_sd"] = d[c].std(ddof=1) if len(d) > 1 else np.nan
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("results/rungE_paper"))
    ap.add_argument("--rung", default="E")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--consensus-only", action="store_true")
    ap.add_argument("--drop", nargs="*", default=DEFAULT_DROP,
                    help="families to exclude (default: gps_rwse)")
    ap.add_argument("--keep-all", action="store_true",
                    help="keep every family, including gps_rwse")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    drop = [] if args.keep_all else list(args.drop)
    models = [m for m in ALL_MODELS if m not in drop]
    n_members = len(models)
    print(f"consensus over {n_members} families: {', '.join(models)}"
          + (f"   (dropped: {', '.join(drop)})" if drop else ""))

    runs = defaultdict(dict)
    per_model_rows = []
    for d in sorted(p for p in args.root.glob(f"{args.rung}_*") if p.is_dir()):
        m = TAG_RE.match(d.name)
        if not m:
            print(f"  [skip] {d.name}")
            continue
        g = m.groupdict()
        if g["model"] in drop:
            continue
        runs[(g["ep"], g["arm"])][g["model"]] = d
        rows = []
        for f in sorted(glob.glob(str(d / "repeat_*_test.csv"))):
            t = pd.read_csv(f)
            if t.y.nunique() < 2:
                continue
            thr = float(t["thr"].iloc[0]) if "thr" in t.columns else 0.5
            rows.append(metrics(t.y, t.p, thr))
        if rows:
            per_model_rows.append(summarise(rows, endpoint=g["ep"], arm=g["arm"],
                                            model=g["model"], rung=args.rung))

    cons_rows = []
    for (ep, arm), members in sorted(runs.items()):
        have = [m for m in models if m in members]
        if len(have) < n_members:
            print(f"  [consensus skipped] {ep} {arm}: {len(have)}/{n_members} members")
            continue
        rows = []
        for k in range(1, args.repeats + 1):
            frames = []
            for mdl in have:
                f = members[mdl] / f"repeat_{k:02d}_test.csv"
                if not f.exists():
                    frames = []
                    break
                frames.append(pd.read_csv(f).set_index("Mapping.ID")[["y", "p"]]
                              .rename(columns={"p": mdl}))
            if not frames:
                continue
            T = frames[0][["y"]].copy()
            for mdl, fr in zip(have, frames):
                T[mdl] = fr[mdl]
            T = T.dropna()
            p = T[have].mean(axis=1).to_numpy()
            y = T["y"].to_numpy().astype(int)
            # the member runs carried the authors' test-fold Youden rule, so
            # the consensus threshold follows the same rule on the same fold
            fpr_y = y
            from sklearn.metrics import roc_curve
            fpr, tpr, th = roc_curve(fpr_y, p)
            thr = float(th[int(np.argmax(tpr - fpr))])
            rows.append(metrics(y, p, thr))
        if rows:
            cons_rows.append(summarise(rows, endpoint=ep, arm=arm,
                                       model=f"consensus_{n_members}", rung=args.rung))

    out = pd.DataFrame((cons_rows if args.consensus_only
                        else per_model_rows + cons_rows))
    if out.empty:
        print("nothing to summarise")
        return 1
    out["_a"] = out.arm.map({a: i for i, a in enumerate(ARM_ORDER)})
    out = out.sort_values(["endpoint", "_a", "model"]).drop(columns="_a")
    f = args.out or args.root / f"metrics_full_rung{args.rung}.csv"
    out.to_csv(f, index=False)

    show = ["Sensitivity", "Specificity", "CCR", "ROC-AUC", "PR-AUC",
            "MCC", "Bal-Acc", "F1"]
    for ep, g in out.groupby("endpoint"):
        print(f"\n=== {ep.upper()} | rung {args.rung} | "
              f"n_test={int(g.n_test.iloc[0])} ({int(g.n_pos.iloc[0])} positive) ===")
        for arm, h in g.groupby("arm", sort=False):
            print(f"\n  {arm}")
            print("    " + f"{'model':12s}" + "".join(f"{c:>12s}" for c in show))
            for _, r in h.iterrows():
                cells = "".join(
                    f"{r[c]:>12.1f}" if c in ("Sensitivity", "Specificity",
                                              "CCR", "Bal-Acc")
                    else f"{r[c]:>12.4f}" for c in show)
                star = " *" if r.model == "consensus_8" else ""
                print(f"    {r.model:12s}{cells}{star}")
    print(f"\nwrote {f}")
    print("* consensus_8 = mean probability over all eight families")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
