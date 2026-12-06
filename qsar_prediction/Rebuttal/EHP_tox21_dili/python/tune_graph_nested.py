#!/usr/bin/env python3
"""Graph models tuned the way they should be tuned on a dataset this size.

Usage:
    python3 python/tune_graph_nested.py --arch sage --endpoint DILI       --out results/nested/dili_sage --repeats 20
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

from tune_graph import load_graphs, predict, train_one  # noqa: E402

# ---------------------------------------------------------------- candidates
# Eight configs spanning capacity x regularisation, kept small to limit the
# bias of picking the best one.
BASE = dict(pool="mean+max", heads=4, jk=False, batch_size=64, lr=1e-3)
CANDIDATES = [
    dict(BASE, hidden=32,  layers=2, dropout=0.3, weight_decay=1e-3),
    dict(BASE, hidden=32,  layers=2, dropout=0.5, weight_decay=1e-2),
    dict(BASE, hidden=64,  layers=2, dropout=0.3, weight_decay=1e-3),
    dict(BASE, hidden=64,  layers=2, dropout=0.5, weight_decay=1e-2),
    dict(BASE, hidden=64,  layers=3, dropout=0.4, weight_decay=1e-3),
    dict(BASE, hidden=128, layers=2, dropout=0.5, weight_decay=1e-3),
    dict(BASE, hidden=128, layers=3, dropout=0.4, weight_decay=1e-4),
    # the previous default, carried through unchanged so the tuning gain is
    # measured against it under the identical ensembling and scoring
    dict(BASE, hidden=128, layers=3, dropout=0.2, weight_decay=1e-5),
]


def inner_score(cand, graphs, tr_ids, in_dim, edge_dim, device, args):
    """Mean AUC over n_folds x n_seeds fits, all inside the training fold."""
    y = np.array([int(graphs[m].y) for m in tr_ids])
    aucs = []
    for s in range(args.inner_seeds):
        skf = StratifiedKFold(n_splits=args.inner_folds, shuffle=True,
                              random_state=1000 + s)
        for tr_i, va_i in skf.split(tr_ids, y):
            tr = [graphs[tr_ids[i]] for i in tr_i]
            va = [graphs[tr_ids[i]] for i in va_i]
            _, auc = train_one(tr, va, in_dim, edge_dim, cand, device,
                               seed=1000 + s, epochs=args.epochs,
                               patience=args.patience)
            aucs.append(auc)
    return float(np.mean(aucs)), float(np.std(aucs, ddof=1))


def fit_ensemble(cand, graphs, tr_ids, te_ids, in_dim, edge_dim, device, args):
    """Train args.seeds models on the training fold, average test probabilities.

    Each model early-stops on its own held-out slice of the TRAINING fold.
    """
    y = np.array([int(graphs[m].y) for m in tr_ids])
    te_ds = [graphs[m] for m in te_ids]
    tel = DataLoader(te_ds, batch_size=256)
    probs = []
    skf = StratifiedKFold(n_splits=args.seeds, shuffle=True, random_state=7)
    for s, (tr_i, va_i) in enumerate(skf.split(tr_ids, y)):
        tr = [graphs[tr_ids[i]] for i in tr_i]
        va = [graphs[tr_ids[i]] for i in va_i]
        model, _ = train_one(tr, va, in_dim, edge_dim, cand, device,
                             seed=2000 + s, epochs=args.final_epochs,
                             patience=args.final_patience)
        p, _, mids = predict(model, tel, device)
        probs.append(pd.Series(p, index=mids))
    P = pd.concat(probs, axis=1)
    return P.mean(axis=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True,
                    choices=["sage", "gcn", "gat", "gin", "gps"])
    ap.add_argument("--endpoint", default="DILI", choices=["DILI", "DICT"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--inner-folds", type=int, default=5)
    ap.add_argument("--inner-seeds", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=5, help="final ensemble size")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--final-epochs", type=int, default=250)
    ap.add_argument("--final-patience", type=int, default=30)
    ap.add_argument("--baseline-only", action="store_true",
                    help="skip the search, use the last candidate (old default)")
    ap.add_argument("--device", default=None,
                    help="cpu or cuda; default auto-detect")
    ap.add_argument("--repeat", type=int, default=None,
                    help="run ONE repeat and exit, for a Slurm array task. "
                         "Writes repeat_KK_test.csv and repeat_KK_meta.json; "
                         "aggregate.py then assembles per_repeat.csv.")
    args = ap.parse_args()

    data = (ROOT / "data" / ("structure_only_1063.csv" if args.endpoint == "DILI"
                             else "structure_only_dict.csv"))
    splits = (ROOT / "splits" / ("structure_only" if args.endpoint == "DILI"
                                 else "structure_only_dict"))
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device else
                          ("cuda" if torch.cuda.is_available() else "cpu"))

    graphs = load_graphs(data)
    in_dim = next(iter(graphs.values())).x.shape[1]
    edge_dim = next(iter(graphs.values())).edge_attr.shape[1]
    print(f"arch {args.arch} | {args.endpoint} | {len(graphs)} graphs | "
          f"atom {in_dim} bond {edge_dim}", flush=True)
    print(f"inner criterion: {args.inner_folds}-fold x {args.inner_seeds} seeds "
          f"= {args.inner_folds * args.inner_seeds} fits per candidate, "
          f"{len(CANDIDATES)} candidates", flush=True)
    print(f"final: {args.seeds}-model ensemble\n", flush=True)

    rows, chosen = [], []
    ks = [args.repeat] if args.repeat else list(range(1, args.repeats + 1))
    for k in ks:
        t0 = time.time()
        tid = set(pd.read_csv(splits / f"repeat_{k}" / f"repeat_{k}-test_ids.csv")
                  ["Mapping.ID"])
        te_ids = [m for m in graphs if m in tid]
        tr_ids = [m for m in graphs if m not in tid]

        if args.baseline_only:
            best, best_s, best_sd = CANDIDATES[-1], None, None
        else:
            scored = []
            for ci, cand in enumerate(CANDIDATES):
                c = dict(cand, arch=args.arch)
                mu, sd = inner_score(c, graphs, tr_ids, in_dim, edge_dim,
                                     device, args)
                scored.append((mu, sd, ci, c))
                print(f"  r{k:02d} cand {ci} h{c['hidden']} L{c['layers']} "
                      f"do{c['dropout']} wd{c['weight_decay']:g} "
                      f"-> inner {mu:.4f} +/- {sd:.4f}", flush=True)
            scored.sort(key=lambda r: -r[0])
            best_s, best_sd, best_ci, best = scored[0][0], scored[0][1], \
                scored[0][2], scored[0][3]
            print(f"  r{k:02d} chose candidate {best_ci} (inner {best_s:.4f})",
                  flush=True)

        best = dict(best, arch=args.arch)
        p = fit_ensemble(best, graphs, tr_ids, te_ids, in_dim, edge_dim,
                         device, args)
        y = pd.Series([int(graphs[m].y) for m in te_ids], index=te_ids)
        p = p.reindex(y.index)
        auc = roc_auc_score(y.values, p.values)
        pd.DataFrame({"Mapping.ID": y.index, "y": y.values, "p": p.values}).to_csv(
            args.out / f"repeat_{k:02d}_test.csv", index=False)
        rows.append(dict(repeat=k, auc=auc, inner=best_s, inner_sd=best_sd,
                         n_test=len(y), secs=round(time.time() - t0, 1),
                         **{f"cfg_{a}": best[a] for a in
                            ("hidden", "layers", "dropout", "weight_decay")}))
        chosen.append(best)
        print(f"repeat {k:2d} | test AUC {auc:.3f} | n {len(y)} | "
              f"{time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(rows)
    if args.repeat is not None:
        # one array task: leave a sidecar, let aggregate.py assemble the table
        (args.out / f"repeat_{args.repeat:02d}_meta.json").write_text(
            json.dumps(dict(rows[0], config=chosen[0]), indent=2, default=str))
        print(f"\nrepeat {args.repeat} done, AUC {rows[0]['auc']:.3f}")
        return 0
    df.to_csv(args.out / "per_repeat.csv", index=False)
    (args.out / "chosen_configs.json").write_text(json.dumps(chosen, indent=2))
    print(f"\n{args.arch} {args.endpoint}: test AUC {df.auc.mean():.3f} +/- "
          f"{df.auc.std(ddof=1):.3f} over {len(df)} repeats "
          f"(min {df.auc.min():.3f} max {df.auc.max():.3f})")
    if not args.baseline_only:
        print("config chosen per repeat:",
              df.groupby(['cfg_hidden', 'cfg_layers', 'cfg_dropout']).size().to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
