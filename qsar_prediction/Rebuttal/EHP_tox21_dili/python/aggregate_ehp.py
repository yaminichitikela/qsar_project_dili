"""Assemble every finished run into one table."""
from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

RUNG = {"A": "honest, pure graph",
        "B": "their selection (encoded block) + their evaluation protocol"
             " + early stopping on the test fold",
        "C": "their selection as substructures + their evaluation protocol"
             " + early stopping on the test fold",
        "D": "honest per-fold selection (encoded block)",
        "E": "their protocol only: full-data selection + test-fold Youden;"
             " no early stopping, full training fold, fixed epoch budget"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("results/rungE_paper"))
    ap.add_argument("--repeats", type=int, default=20)
    args = ap.parse_args()

    rows, missing = [], []
    for d in sorted(p for p in args.root.glob("*") if p.is_dir()):
        fs = sorted(glob.glob(str(d / "repeat_*_test.csv")))
        if not fs:
            continue
        aucs, bas, mccs = [], [], []
        for f in fs:
            t = pd.read_csv(f)
            if t.y.nunique() < 2:
                continue
            aucs.append(roc_auc_score(t.y, t.p))
            thr = float(t["thr"].iloc[0]) if "thr" in t.columns else 0.5
            pred = (t.p >= thr).astype(int)
            tp = int(((t.y == 1) & (pred == 1)).sum())
            tn = int(((t.y == 0) & (pred == 0)).sum())
            fp = int(((t.y == 0) & (pred == 1)).sum())
            fn = int(((t.y == 1) & (pred == 0)).sum())
            se, sp = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
            den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
            bas.append((se + sp) / 2)
            mccs.append(0.0 if den == 0 else (tp * tn - fp * fn) / den)
        if not aucs:
            continue
        if len(fs) < args.repeats:
            missing.append((d.name, len(fs)))
        meta = {}
        mf = d / "meta.json"
        if mf.exists():
            try:
                meta = json.loads(mf.read_text())
            except json.JSONDecodeError:
                pass
        a = np.array(aucs)
        rows.append(dict(
            tag=d.name, rung=d.name[0] if d.name[0] in RUNG else "?",
            model=meta.get("model", ""), arm=meta.get("arm", ""),
            endpoint=meta.get("endpoint", ""),
            n_features=meta.get("n_features", ""),
            annot_bits=meta.get("annot_bits", ""),
            atom_dim=meta.get("atom_dim", ""),
            protocol=",".join(meta.get("protocol", [])) or "none",
            inflated=meta.get("inflated", ""),
            hp_mode=meta.get("hp_mode", ""),
            n_repeats=len(a), auc=a.mean(), auc_sd=a.std(ddof=1) if len(a) > 1 else np.nan,
            ba=float(np.mean(bas)), mcc=float(np.mean(mccs))))

    if not rows:
        print(f"no finished runs under {args.root}")
        return 0
    df = pd.DataFrame(rows).sort_values(["endpoint", "rung", "arm", "auc"],
                                        ascending=[True, True, True, False])
    out = args.root / "run_summary.csv"
    df.to_csv(out, index=False)

    for (ep, rung), g in df.groupby(["endpoint", "rung"]):
        print(f"\n=== {ep} | rung {rung}: {RUNG.get(rung, '?')} ===")
        for arm, h in g.groupby("arm"):
            print(f"  {arm}")
            for _, r in h.iterrows():
                print(f"    {r.model:11s} AUC {r.auc:.3f} +/- "
                      f"{0 if pd.isna(r.auc_sd) else r.auc_sd:.3f}  "
                      f"BA {r.ba:.3f}  MCC {r.mcc:.3f}  ({r.n_repeats} reps)")
    if missing:
        print("\nINCOMPLETE (resubmit these; the driver resumes):")
        for t, n in missing:
            print(f"  {t}  {n}/{args.repeats}")
    print(f"\nwrote {out}  ({len(df)} runs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
