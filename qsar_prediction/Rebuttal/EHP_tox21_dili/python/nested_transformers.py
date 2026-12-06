#!/usr/bin/env python3
"""Nested tuning for the two graph transformers on the EHP splits.

Usage:
    python3 python/nested_transformers.py --arch gps_lap --endpoint DICT       --out results/nested/dict_gps_lap --repeat $SLURM_ARRAY_TASK_ID
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch_geometric.loader import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import run_transformers_structure_only as T  # noqa: E402

# ---------------------------------------------------------------- candidates
# Capacity x regularisation. Graphormer's grid starts smaller because its
# attention cost grows with hidden size.
def candidates(arch: str) -> list[dict]:
    base = dict(batch_size=64, lr=3e-4)
    if arch == "graphormer":
        grid = [
            dict(hidden=64,  num_layers=2, num_heads=4, dropout=0.3, weight_decay=1e-3),
            dict(hidden=64,  num_layers=3, num_heads=4, dropout=0.5, weight_decay=1e-2),
            dict(hidden=128, num_layers=2, num_heads=4, dropout=0.3, weight_decay=1e-3),
            dict(hidden=128, num_layers=2, num_heads=8, dropout=0.5, weight_decay=1e-2),
            dict(hidden=128, num_layers=3, num_heads=8, dropout=0.4, weight_decay=1e-3),
            dict(hidden=256, num_layers=3, num_heads=8, dropout=0.5, weight_decay=1e-3),
            dict(hidden=256, num_layers=4, num_heads=8, dropout=0.4, weight_decay=1e-4),
        ]
    else:
        grid = [
            dict(hidden=64,  num_layers=2, num_heads=4, dropout=0.3, weight_decay=1e-3),
            dict(hidden=128, num_layers=2, num_heads=4, dropout=0.3, weight_decay=1e-3),
            dict(hidden=128, num_layers=2, num_heads=4, dropout=0.5, weight_decay=1e-2),
            dict(hidden=128, num_layers=3, num_heads=8, dropout=0.4, weight_decay=1e-3),
            dict(hidden=256, num_layers=3, num_heads=4, dropout=0.5, weight_decay=1e-3),
            dict(hidden=256, num_layers=4, num_heads=8, dropout=0.4, weight_decay=1e-4),
            dict(hidden=384, num_layers=4, num_heads=4, dropout=0.3, weight_decay=1e-4),
        ]
    out = [dict(base, **g) for g in grid]
    # last candidate = the manuscript's published winning config, untouched
    fam = "graphormer" if arch == "graphormer" else "gps"
    cfg = json.loads((T.CONFIG_DIR / T.CONFIG_FILE[fam]).read_text())
    out.append(dict(base, hidden=cfg["hidden"], num_layers=cfg["num_layers"],
                    num_heads=cfg["num_heads"], dropout=cfg["dropout"],
                    lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0)))
    return out


def finalize(cand: dict, arch: str, pe: str) -> dict:
    """Fill in the fields make_model/train_one expect."""
    return dict(cand, sign_flip=(pe == "lap"))


def inner_score(cand, fam, graphs, tr_ids, device, args):
    y = np.array([int(graphs[m].y) for m in tr_ids])
    aucs = []
    for s in range(args.inner_seeds):
        skf = StratifiedKFold(n_splits=args.inner_folds, shuffle=True,
                              random_state=1000 + s)
        for tr_i, va_i in skf.split(tr_ids, y):
            tr = [graphs[tr_ids[i]] for i in tr_i]
            va = [graphs[tr_ids[i]] for i in va_i]
            _, auc = T.train_one(tr, va, fam, cand, device, seed=1000 + s,
                                 epochs=args.epochs, patience=args.patience)
            aucs.append(auc)
    return float(np.mean(aucs)), float(np.std(aucs, ddof=1))


def fit_ensemble(cand, fam, graphs, tr_ids, te_ids, device, args):
    y = np.array([int(graphs[m].y) for m in tr_ids])
    tel = DataLoader([graphs[m] for m in te_ids], batch_size=128)
    skf = StratifiedKFold(n_splits=args.seeds, shuffle=True, random_state=7)
    probs = []
    for s, (tr_i, va_i) in enumerate(skf.split(tr_ids, y)):
        tr = [graphs[tr_ids[i]] for i in tr_i]
        va = [graphs[tr_ids[i]] for i in va_i]
        model, _ = T.train_one(tr, va, fam, cand, device, seed=2000 + s,
                               epochs=args.final_epochs,
                               patience=args.final_patience)
        p, _ = T.predict(model, fam, tel, device)
        probs.append(p)
    return np.mean(np.vstack(probs), axis=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True,
                    choices=["graphormer", "gps_lap", "gps_rwse"])
    ap.add_argument("--endpoint", default="DILI", choices=["DILI", "DICT"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repeat", type=int, default=None,
                    help="run one repeat (Slurm array task) and exit")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--inner-folds", type=int, default=5)
    ap.add_argument("--inner-seeds", type=int, default=3)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--final-epochs", type=int, default=250)
    ap.add_argument("--final-patience", type=int, default=30)
    ap.add_argument("--baseline-only", action="store_true",
                    help="use the manuscript config only, no search")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    fam = "graphormer" if args.arch == "graphormer" else "gps"
    pe = {"graphormer": "lap", "gps_lap": "lap", "gps_rwse": "rwse"}[args.arch]
    data = (ROOT / "data" / ("structure_only_1063.csv" if args.endpoint == "DILI"
                             else "structure_only_dict.csv"))
    splits = (ROOT / "splits" / ("structure_only" if args.endpoint == "DILI"
                                 else "structure_only_dict"))
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device else
                          ("cuda" if torch.cuda.is_available() else "cpu"))

    cands = [finalize(c, args.arch, pe) for c in candidates(args.arch)]
    if args.baseline_only:
        cands = cands[-1:]
    graphs = T.build_graphs(data, fam, pe, verbose=False)
    print(f"arch {args.arch} | {args.endpoint} | {len(graphs)} graphs | "
          f"device {device}", flush=True)
    print(f"{len(cands)} candidates x {args.inner_folds}-fold x "
          f"{args.inner_seeds} seeds; final {args.seeds}-model ensemble\n",
          flush=True)

    ks = [args.repeat] if args.repeat else list(range(1, args.repeats + 1))
    rows = []
    for k in ks:
        t0 = time.time()
        tid = set(pd.read_csv(splits / f"repeat_{k}" / f"repeat_{k}-test_ids.csv")
                  ["Mapping.ID"])
        te_ids = [m for m in graphs if m in tid]
        tr_ids = [m for m in graphs if m not in tid]

        if len(cands) == 1:
            best, best_s, best_sd, best_ci = cands[0], None, None, 0
        else:
            scored = []
            for ci, c in enumerate(cands):
                mu, sd = inner_score(c, fam, graphs, tr_ids, device, args)
                scored.append((mu, sd, ci, c))
                print(f"  r{k:02d} cand {ci} h{c['hidden']} L{c['num_layers']} "
                      f"H{c['num_heads']} do{c['dropout']:.2f} "
                      f"wd{c['weight_decay']:g} -> inner {mu:.4f} +/- {sd:.4f}",
                      flush=True)
            scored.sort(key=lambda r: -r[0])
            best_s, best_sd, best_ci, best = scored[0]
            print(f"  r{k:02d} chose candidate {best_ci} (inner {best_s:.4f})",
                  flush=True)

        p = fit_ensemble(best, fam, graphs, tr_ids, te_ids, device, args)
        y = np.array([int(graphs[m].y) for m in te_ids])
        auc = roc_auc_score(y, p)
        pd.DataFrame({"Mapping.ID": te_ids, "y": y, "p": p}).to_csv(
            args.out / f"repeat_{k:02d}_test.csv", index=False)
        row = dict(repeat=k, auc=auc, inner=best_s, inner_sd=best_sd,
                   cand=best_ci, n_test=len(y), secs=round(time.time() - t0, 1),
                   **{f"cfg_{a}": best[a] for a in
                      ("hidden", "num_layers", "num_heads", "dropout",
                       "weight_decay")})
        rows.append(row)
        (args.out / f"repeat_{k:02d}_meta.json").write_text(
            json.dumps(dict(row, config=best), indent=2, default=str))
        print(f"repeat {k:2d} | test AUC {auc:.3f} | n {len(y)} | "
              f"{time.time()-t0:.0f}s", flush=True)

    if args.repeat is None:
        df = pd.DataFrame(rows)
        df.to_csv(args.out / "per_repeat.csv", index=False)
        print(f"\n{args.arch} {args.endpoint}: test AUC {df.auc.mean():.3f} "
              f"+/- {df.auc.std(ddof=1):.3f} over {len(df)} repeats")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
