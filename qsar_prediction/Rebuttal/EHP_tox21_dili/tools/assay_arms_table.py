"""One table per Assay+Structure case: their published value, the same cell
reproduced under their own full-data selection, the same cell done honestly
(selection inside the training fold), and our graph models on their splits.
"""
import glob, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

RP = "results/reproduce_published"
AG = "results/assay_graph"


def graph_auc(tag):
    fs = sorted(glob.glob(f"{AG}/{tag}/repeat_*_test.csv"))
    if not fs:
        return None
    v = [roc_auc_score(d.y, d.p) for d in (pd.read_csv(f) for f in fs)]
    return np.array(v)


for ep in ("DILI", "DICT"):
    for arm in ("new", "old"):
        print(f"\n{'='*78}\n{ep}   Assay ({arm}) + Structure\n{'='*78}")
        rows = []
        for scope, lbl in (("full", "their selection protocol (full data)"),
                           ("train", "honest (selection inside training fold)")):
            f = f"{RP}/cells_{ep}_{arm}_{scope}.csv"
            if not os.path.exists(f):
                print(f"  [{scope} not finished]")
                continue
            d = pd.read_csv(f)
            b = d.loc[d.our_auc.idxmax()]
            rows.append((f"best of their 19 cells, {lbl}", b.our_auc, b.our_auc_sd,
                         f"{b.sel_method} {b.cutoff:g} + {b.model}"))
            if scope == "full":
                pb = d.loc[d.pub_auc.idxmax()]
                print(f"  published best      AUC {pb.pub_auc:.2f}"
                      f"   <- {pb.sel_method} {pb.cutoff:g} + {pb.model}")
                print(f"  reproduction of it  AUC {pb.our_auc:.3f} +/- {pb.our_auc_sd:.3f}"
                      f"   (delta {pb.our_auc - pb.pub_auc:+.3f})")
                print(f"  mean over 19 cells  {d.our_auc.mean():.3f} vs published "
                      f"{d.pub_auc.mean():.3f} ({d.our_auc.mean()-d.pub_auc.mean():+.3f}), "
                      f"{int((d.our_auc-d.pub_auc).abs().le(0.02).sum())}/19 within 0.02")
        ff, tf = (f"{RP}/cells_{ep}_{arm}_full.csv", f"{RP}/cells_{ep}_{arm}_train.csv")
        if os.path.exists(ff) and os.path.exists(tf):
            a = pd.read_csv(ff); b = pd.read_csv(tf)
            k = ["sel_method", "cutoff", "model"]
            m = a[k + ["our_auc"]].merge(b[k + ["our_auc"]], on=k,
                                         suffixes=("_full", "_honest"))
            dd = m.our_auc_full - m.our_auc_honest
            print(f"  cost of their selection protocol: {dd.mean():+.3f} AUC "
                  f"(range {dd.min():+.3f} to {dd.max():+.3f}, "
                  f"{int((dd > 0).sum())}/{len(dd)} cells inflated)")
        for name, a, sd, how in rows:
            print(f"  {name:48s} {a:.3f} +/- {sd:.3f}   <- {how}")

        print("  --- our graph models, same splits, same metric ---")
        for tag, lbl in ((f"{ep.lower()}_graph", "GNN, structure only (no assay)"),
                         (f"{ep.lower()}_{arm}_fp_assay", "assay vector only"),
                         (f"{ep.lower()}_{arm}_hybrid_assay", "GNN + assay"),
                         (f"{ep.lower()}_hybrid_bits", "GNN + ECFP4, no assay"),
                         (f"{ep.lower()}_{arm}_hybrid_both", "GNN + assay + ECFP4")):
            v = graph_auc(tag)
            if v is None:
                print(f"  {lbl:48s} [not finished]")
            else:
                print(f"  {lbl:48s} {v.mean():.3f} +/- {v.std(ddof=1):.3f}"
                      f"   ({len(v)} repeats)")
