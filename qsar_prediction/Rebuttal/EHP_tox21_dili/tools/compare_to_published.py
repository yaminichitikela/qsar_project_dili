"""Our graph models vs the EHP paper's published numbers, arm by arm."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ARM_LABEL = {"structure": "Structure only",
             "assay_new_structure": "Assay (new) + Structure",
             "assay_old_structure": "Assay (old) + Structure",
             "assay_new_only": "Assay only (new)",
             "assay_old_only": "Assay only (old)"}
ARM_ORDER = list(ARM_LABEL)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("results/rungE_paper"))
    ap.add_argument("--rung", default="E",
                    help="E = their protocol only (the apples-to-apples claim)")
    ap.add_argument("--repeats", type=int, default=20)
    # the same file submit_all.sh read, so the cell printed here is the cell
    # that was run; AUC ties are broken on MCC, as Table S4 does.
    ap.add_argument("--published", type=Path,
                    default=Path("data/published_best_cell.csv"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    pub = pd.read_csv(args.published)
    if "sel_method" not in pub.columns:
        raise SystemExit(f"{args.published} is not a best-cell table")
    # already one row per (arm, endpoint); reduce anyway so a full 190-cell
    # table also works. pub_mcc is absent once reduced, so key on it only when
    # present.
    keys = ["pub_auc"] + (["pub_mcc"] if "pub_mcc" in pub.columns else [])
    best = (pub.sort_values(keys, ascending=False)
               .groupby(["arm", "endpoint"], as_index=False).head(1))

    runs = pd.read_csv(args.root / "run_summary.csv")
    # run_summary says "DILI", consensus_summary says "dili"; match
    # case-insensitively or the per-family column comes back empty.
    runs["ep"] = runs.endpoint.astype(str).str.lower()
    runs = runs[(runs.rung == args.rung) & (runs.n_repeats >= args.repeats)]
    cons_f = args.root / "consensus_summary.csv"
    cons = pd.read_csv(cons_f) if cons_f.exists() else pd.DataFrame()
    if len(cons):
        cons["ep"] = cons.endpoint.astype(str).str.lower()
        cons = cons[(cons.selection == f"rung{args.rung}")
                    & (cons.n_repeats >= args.repeats)
                    & (cons.n_members == 8)]

    rows = []
    for ep in ("DILI", "DICT"):
        for arm in ARM_ORDER:
            b = best[(best.arm == arm) & (best.endpoint == ep)]
            if b.empty:
                continue
            b = b.iloc[0]
            r = runs[(runs.arm == arm) & (runs.ep == ep.lower())]
            c = cons[(cons.arm == arm) & (cons.ep == ep.lower())
                     & (cons.consensus == "consensus_full")] if len(cons) \
                else pd.DataFrame()
            top = r.loc[r.auc.idxmax()] if len(r) else None
            rows.append(dict(
                endpoint=ep, arm=ARM_LABEL[arm],
                pub_auc=b.pub_auc, pub_model=b.model,
                pub_sel=f"{b.sel_method}/{b.cutoff:g}",
                cons_auc=float(c.auc.iloc[0]) if len(c) else float("nan"),
                cons_sd=float(c.auc_sd.iloc[0]) if len(c) else float("nan"),
                best_auc=float(top.auc) if top is not None else float("nan"),
                best_model=top.model if top is not None else "",
                n_families=len(r)))
    t = pd.DataFrame(rows)
    t["d_cons"] = t.cons_auc - t.pub_auc
    t["d_best"] = t.best_auc - t.pub_auc

    for ep, g in t.groupby("endpoint", sort=False):
        print(f"\n=== {ep} | rung {args.rung} vs published (Table S3 best cell) ===")
        print(f"{'arm':26s} {'theirs':>7s} {'(cell)':>18s} "
              f"{'cons-8':>8s} {'delta':>7s} {'best':>8s} {'delta':>7s}  fam")
        for _, r in g.iterrows():
            print(f"{r.arm:26s} {r.pub_auc:7.3f} "
                  f"{r.pub_model + ' ' + r.pub_sel:>18s} "
                  f"{r.cons_auc:8.3f} {r.d_cons:+7.3f} "
                  f"{r.best_auc:8.3f} {r.d_best:+7.3f}  {r.n_families}/8 "
                  f"({r.best_model})")
        w = g.d_cons.notna().sum()
        if w:
            print(f"  consensus-8 beats their best cell in "
                  f"{int((g.d_cons > 0).sum())}/{w} arms, "
                  f"mean delta {g.d_cons.mean():+.3f}")
    out = args.out or args.root / f"compare_rung{args.rung}_vs_published.csv"
    t.to_csv(out, index=False)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
