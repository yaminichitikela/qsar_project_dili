"""Consensus over the runs produced by run_ehp_comparison.py.

Usage:
    python3 python/consensus_ehp.py                      # every group found
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

GROUPS = {"consensus_gnn": ["gcn", "gat", "gin", "sage"],
          "consensus_gt": ["graphormer", "gps_lap", "gps_rwse"],
          "consensus_full": ["gcn", "gat", "gin", "sage", "mvgnn",
                             "graphormer", "gps_lap", "gps_rwse"]}
MODEL_RE = "|".join(sorted(GROUPS["consensus_full"], key=len, reverse=True))
# run tags: <rung>_<endpoint>_<arm>_<model>; arm is non-greedy so the model,
# which may contain an underscore, binds last.
TAG_RE = re.compile(rf"^(?P<rung>[ABCDE])_(?P<ep>dili|dict)_(?P<arm>.+?)"
                    rf"_(?P<model>{MODEL_RE})$")
# auto-generated tags take the form
# <endpoint>_<arm>_<model>_<sel>_protocol-<steps>
TAG_RE_OLD = re.compile(rf"^(?P<ep>dili|dict)_(?P<arm>.+?)_(?P<model>{MODEL_RE})"
                        rf"_(?P<sel>.+?)_protocol-(?P<proto>.+)$")


def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[int(np.argmax(tpr - fpr))])


def metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (sens + spec) / 2, (0.0 if den == 0 else (tp * tn - fp * fn) / den)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path,
                    default=Path(__file__).resolve().parent.parent / "results" / "rungE_paper")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--require-complete", action="store_true",
                    help="skip a consensus unless every member run is present")
    ap.add_argument("--groups", nargs="+", default=["consensus_full"],
                    choices=sorted(GROUPS) + ["all"],
                    help="which consensus definitions to report "
                         "(default: consensus_full, the eight-model mean)")
    ap.add_argument("--rungs", nargs="+", default=None,
                    help="only these rungs, e.g. --rungs E (default: all found)")
    args = ap.parse_args()
    groups = GROUPS if "all" in args.groups else \
        {k: v for k, v in GROUPS.items() if k in args.groups}
    keep = {r.upper() for r in args.rungs} if args.rungs else None

    runs = defaultdict(dict)       # (ep, arm, sel, protocol) -> {model: dir}
    for d in sorted(args.root.glob("*")):
        if not d.is_dir():
            continue
        m = TAG_RE.match(d.name)
        if m:
            g = m.groupdict()
            if keep and g["rung"] not in keep:
                continue
            # B/C/E need the test-fold threshold; A and D are honest.
            proto = {"A": "none", "D": "none"}.get(g["rung"], "protocol_matched")
            key = (g["ep"], g["arm"], f"rung{g['rung']}", proto)
        else:
            m = TAG_RE_OLD.match(d.name)
            if not m:
                print(f"  [skip unparseable run dir] {d.name}")
                continue
            g = m.groupdict()
            key = (g["ep"], g["arm"], g["sel"], g["proto"])
        runs[key][g["model"]] = d
    if not runs:
        raise SystemExit(f"no runs found under {args.root}"
                         + (f" for rung(s) {', '.join(sorted(keep))}" if keep else ""))

    out_rows = []
    for key, members in sorted(runs.items()):
        ep, arm, sel, proto = key
        print(f"\n=== {ep.upper()} | {arm} | {sel} | protocol-{proto} ===")
        print(f"  members present: {', '.join(sorted(members))}")
        # rungs B and C take the threshold from the test fold; rung A does not
        test_fold_thr = ("threshold" in proto) or proto == "protocol_matched"
        for gname, need in groups.items():
            have = [m for m in need if m in members]
            if not have or (args.require_complete and len(have) < len(need)):
                print(f"  {gname:15s} skipped ({len(have)}/{len(need)} members)")
                continue
            aucs, bas, mccs, used = [], [], [], 0
            for k in range(1, args.repeats + 1):
                te, va = [], []
                for mdl in have:
                    f = members[mdl] / f"repeat_{k:02d}_test.csv"
                    fv = members[mdl] / f"repeat_{k:02d}_val.csv"
                    if not f.exists():
                        te = []; break
                    te.append(pd.read_csv(f).set_index("Mapping.ID")[["y", "p"]]
                              .rename(columns={"p": mdl}))
                    if fv.exists():
                        va.append(pd.read_csv(fv).set_index("Mapping.ID")[["y", "p"]]
                                  .rename(columns={"p": mdl}))
                if not te:
                    continue
                T = te[0][["y"]].copy()
                for mdl, d in zip(have, te):
                    T[mdl] = d[mdl]
                T = T.dropna()
                pt = T[have].mean(axis=1).to_numpy(); yt = T["y"].to_numpy().astype(int)
                if test_fold_thr or len(va) != len(have):
                    thr = youden(yt, pt)
                else:
                    V = va[0][["y"]].copy()
                    for mdl, d in zip(have, va):
                        V[mdl] = d[mdl]
                    V = V.dropna()
                    thr = youden(V["y"].to_numpy().astype(int),
                                 V[have].mean(axis=1).to_numpy())
                ba, mcc = metrics(yt, pt, thr)
                aucs.append(roc_auc_score(yt, pt)); bas.append(ba); mccs.append(mcc)
                used += 1
            if not aucs:
                print(f"  {gname:15s} no usable repeats")
                continue
            a = np.array(aucs)
            print(f"  {gname:15s} AUC {a.mean():.3f} +/- {a.std(ddof=1):.3f} | "
                  f"BA {np.mean(bas):.3f} | MCC {np.mean(mccs):.3f} | "
                  f"{used} repeats | {len(have)} members")
            out_rows.append(dict(endpoint=ep, arm=arm, selection=sel,
                                 protocol=proto,
                                 consensus=gname, n_members=len(have),
                                 members="+".join(have), n_repeats=used,
                                 auc=a.mean(), auc_sd=a.std(ddof=1),
                                 ba=np.mean(bas), mcc=np.mean(mccs),
                                 inflated=bool(proto != "none" or "full" in sel
                                               or sel in ("rungB", "rungC", "rungE"))))
    if out_rows:
        f = args.root / "consensus_summary.csv"
        pd.DataFrame(out_rows).to_csv(f, index=False)
        print(f"\nwrote {f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
