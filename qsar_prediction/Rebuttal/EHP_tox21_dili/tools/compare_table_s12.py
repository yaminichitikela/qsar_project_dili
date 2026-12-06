"""Our rung E against the EHP paper's Table S12, in Table S12's own layout."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ARM = "assay_new_structure"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", type=Path,
                    default=Path("results/rungE_paper/metrics_full_rungE.csv"))
    ap.add_argument("--s12", type=Path,
                    default=Path("data/published_table_s12.csv"))
    ap.add_argument("--out", type=Path,
                    default=Path("results/rungE_paper/compare_table_s12.csv"))
    args = ap.parse_args()

    if not args.metrics.exists():
        raise SystemExit(f"{args.metrics} not found -- run:\n"
                         "  bash tools/wahab_pull.sh\n"
                         "  python3 python/metrics_full.py --rung E")
    pub = pd.read_csv(args.s12)
    ours = pd.read_csv(args.metrics)
    ours = ours[ours.arm == ARM].copy()
    # metrics_full emits Bal-Acc as a percentage; Table S12 uses a fraction
    ours["ba"] = ours["Bal-Acc"] / 100.0
    ours["ba_sd"] = ours["Bal-Acc_sd"] / 100.0
    ours = ours.rename(columns={"MCC": "mcc", "MCC_sd": "mcc_sd",
                                "ROC-AUC": "auc", "ROC-AUC_sd": "auc_sd"})
    ours["endpoint"] = ours.endpoint.str.upper()

    rows = []
    for ep in ("DICT", "DILI"):
        for _, r in pub[pub.endpoint == ep].iterrows():
            rows.append(dict(side="EHP Table S12", endpoint=ep, model=r.model,
                             ba=r.ba, ba_sd=r.ba_sd, mcc=r.mcc, mcc_sd=r.mcc_sd,
                             auc=r.auc, auc_sd=r.auc_sd,
                             n_feat=int(r.n_assay + r.n_struct)))
        g = ours[ours.endpoint == ep]
        for _, r in g.sort_values("auc", ascending=False).iterrows():
            rows.append(dict(side="ours (rung E)", endpoint=ep, model=r.model,
                             ba=r.ba, ba_sd=r.ba_sd, mcc=r.mcc, mcc_sd=r.mcc_sd,
                             auc=r.auc, auc_sd=r.auc_sd,
                             n_feat=int(r.n_test * 0 + r.get("n_features", 0))
                             if "n_features" in r else None))
    t = pd.DataFrame(rows)
    t.to_csv(args.out, index=False)

    def pm(m, s):
        return f"{m:.2f}±{s:.2f}" if pd.notna(s) else f"{m:.2f}"

    for ep in ("DICT", "DILI"):
        g = t[t.endpoint == ep]
        nf = int(pub[pub.endpoint == ep].iloc[0][["n_assay", "n_struct"]].sum())
        print(f"\n=== {ep} | Assay (new) + Structure | {nf} features "
              f"({pub[pub.endpoint==ep].iloc[0].n_assay} assays + "
              f"{pub[pub.endpoint==ep].iloc[0].n_struct} structures) ===")
        print(f"  {'':16s}{'BA':>12s}{'MCC':>12s}{'AUC_ROC':>12s}")
        for side in ("EHP Table S12", "ours (rung E)"):
            h = g[g.side == side]
            if h.empty:
                continue
            print(f"  -- {side}")
            for _, r in h.iterrows():
                print(f"  {r.model:16s}{pm(r.ba, r.ba_sd):>12s}"
                      f"{pm(r.mcc, r.mcc_sd):>12s}{pm(r.auc, r.auc_sd):>12s}")
        best_pub = g[g.side == "EHP Table S12"].auc.max()
        o = g[g.side == "ours (rung E)"]
        if not o.empty:
            c = o[o.model == "consensus_8"]
            v = float(c.auc.iloc[0]) if len(c) else float(o.auc.max())
            print(f"  consensus-8 AUC {v:.3f} vs their best S12 AUC "
                  f"{best_pub:.3f}   delta {v - best_pub:+.3f}")
    print(f"\nwrote {args.out}")
    print("\nAUC_ROC is threshold-free. BA and MCC use Youden's J on the test "
          "fold on BOTH sides -- the authors' rule, and optimistic.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
