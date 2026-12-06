#!/usr/bin/env python3
"""Optuna-tuned graph models on the EHP 2026 structure-only DILI arm.

Usage:
    python3 python/tune_graph.py --arch sage --trials 40
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import (GATConv, GCNConv, GINEConv, GPSConv,
                                SAGEConv, global_add_pool, global_max_pool,
                                global_mean_pool)

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# ---------------------------------------------------------------- featurisation
HYBRID = [Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
          Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
          Chem.rdchem.HybridizationType.SP3D2]
ATOMS = [6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14, 34, 11, 19, 20, 12, 26, 30, 29, 78]
BONDS = [Chem.rdchem.BondType.SINGLE, Chem.rdchem.BondType.DOUBLE,
         Chem.rdchem.BondType.TRIPLE, Chem.rdchem.BondType.AROMATIC]


def onehot(x, allowed):
    v = [0] * (len(allowed) + 1)
    v[allowed.index(x) if x in allowed else len(allowed)] = 1
    return v


def atom_features(a):
    return (onehot(a.GetAtomicNum(), ATOMS)
            + onehot(a.GetTotalDegree(), [0, 1, 2, 3, 4, 5])
            + onehot(a.GetFormalCharge(), [-2, -1, 0, 1, 2])
            + onehot(a.GetTotalNumHs(), [0, 1, 2, 3, 4])
            + onehot(a.GetHybridization(), HYBRID)
            + onehot(a.GetChiralTag(), list(Chem.rdchem.ChiralType.values.values())[:4])
            + [float(a.GetIsAromatic()), float(a.IsInRing()),
               a.GetMass() * 0.01, float(a.IsInRingSize(3)),
               float(a.IsInRingSize(4)), float(a.IsInRingSize(5)),
               float(a.IsInRingSize(6))])


def bond_features(b):
    return (onehot(b.GetBondType(), BONDS)
            + [float(b.GetIsConjugated()), float(b.IsInRing())])


def mol_to_data(smiles, y, mid):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)
    src, dst, eattr = [], [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bf = bond_features(b)
        src += [i, j]; dst += [j, i]; eattr += [bf, bf]
    if not src:
        src, dst = [0], [0]
        eattr = [[0.0] * (len(BONDS) + 3)]
    d = Data(x=x,
             edge_index=torch.tensor([src, dst], dtype=torch.long),
             edge_attr=torch.tensor(eattr, dtype=torch.float),
             y=torch.tensor([float(y)]))
    d.mid = mid
    return d


# ---------------------------------------------------------------------- model
def make_conv(arch, d_in, d_out, edge_dim, heads):
    if arch == "sage":
        return SAGEConv(d_in, d_out, aggr="mean")
    if arch == "gcn":
        return GCNConv(d_in, d_out)
    if arch == "gat":
        return GATConv(d_in, d_out // heads, heads=heads, concat=True,
                       edge_dim=edge_dim)
    if arch == "gin":
        mlp = nn.Sequential(nn.Linear(d_in, d_out), nn.ReLU(), nn.Linear(d_out, d_out))
        return GINEConv(mlp, train_eps=True, edge_dim=edge_dim)
    if arch == "gps":
        mlp = nn.Sequential(nn.Linear(d_out, d_out), nn.ReLU(), nn.Linear(d_out, d_out))
        return GPSConv(d_out, GINEConv(mlp, train_eps=True, edge_dim=edge_dim),
                       heads=heads, dropout=0.1, attn_type="multihead")
    raise ValueError(arch)


POOLS = {"mean": [global_mean_pool], "max": [global_max_pool],
         "mean+max": [global_mean_pool, global_max_pool],
         "mean+max+add": [global_mean_pool, global_max_pool, global_add_pool]}


class GraphNet(nn.Module):
    def __init__(self, in_dim, edge_dim, arch, hidden, layers, dropout,
                 pool, heads, jk):
        super().__init__()
        self.arch, self.dropout, self.jk = arch, dropout, jk
        self.pool_fns = POOLS[pool]
        self.inp = nn.Linear(in_dim, hidden) if arch == "gps" else nn.Identity()
        self.convs, self.bns = nn.ModuleList(), nn.ModuleList()
        d = hidden if arch == "gps" else in_dim
        for _ in range(layers):
            self.convs.append(make_conv(arch, d, hidden, edge_dim, heads))
            self.bns.append(nn.BatchNorm1d(hidden))
            d = hidden
        n_rep = layers if jk else 1
        self.head = nn.Sequential(
            nn.Linear(len(self.pool_fns) * hidden * n_rep, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, data):
        x, ei, ea, batch = data.x, data.edge_index, data.edge_attr, data.batch
        x = self.inp(x)
        hs = []
        for conv, bn in zip(self.convs, self.bns):
            if self.arch == "gps":
                x = conv(x, ei, batch, edge_attr=ea)
            elif self.arch in ("gin", "gat"):
                x = conv(x, ei, ea)
            else:
                x = conv(x, ei)
            x = F.relu(bn(x))
            x = F.dropout(x, p=self.dropout, training=self.training)
            if self.jk:
                hs.append(x)
        reps = hs if self.jk else [x]
        g = torch.cat([f(h, batch) for h in reps for f in self.pool_fns], dim=1)
        return self.head(g).squeeze(-1)


# ------------------------------------------------------------------- training
def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    return float(thr[np.flatnonzero(j == j.max())[-1]])


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ps, ys, ms = [], [], []
    for b in loader:
        b = b.to(device)
        ps.append(torch.sigmoid(model(b)).cpu().numpy())
        ys.append(b.y.cpu().numpy())
        ms += list(b.mid)
    return np.concatenate(ps), np.concatenate(ys), ms


def train_one(tr_ds, va_ds, in_dim, edge_dim, cfg, device, seed,
              epochs, patience):
    torch.manual_seed(seed); np.random.seed(seed)
    model = GraphNet(in_dim, edge_dim, cfg["arch"], cfg["hidden"], cfg["layers"],
                     cfg["dropout"], cfg["pool"], cfg["heads"], cfg["jk"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    tl = DataLoader(tr_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=True)
    vl = DataLoader(va_ds, batch_size=256)
    ytr = np.array([float(d.y) for d in tr_ds])
    pw = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1),
                      dtype=torch.float, device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for b in tl:
            b = b.to(device)
            opt.zero_grad()
            crit(model(b), b.y).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
        pv, yv, _ = predict(model, vl, device)
        auc = roc_auc_score(yv, pv) if len(np.unique(yv)) > 1 else 0.5
        if auc > best:
            best, bad = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best


def load_graphs(data_csv):
    lab = pd.read_csv(data_csv, usecols=["Mapping.ID", "endpoint"])
    # data/smiles.csv is a verbatim export of Table S1's ID/SMILES pair, so a
    # run needs no SI workbook; the workbook is the fallback.
    csv = ROOT / "data" / "smiles.csv"
    if csv.exists():
        smi = pd.read_csv(csv)
    else:
        xlsx = ROOT.parent.parent / "liver" / "expandedtox21data" / "hp6c00052_si_002.xlsx"
        smi = pd.read_excel(xlsx, "Excel Table S1", header=2)[["Mapping ID", "Structure"]]
    smi = smi.rename(columns={"Mapping ID": "Mapping.ID"})
    df = lab.merge(smi, on="Mapping.ID", how="left")
    g = {}
    for _, r in df.iterrows():
        d = mol_to_data(r["Structure"], int(r["endpoint"]), r["Mapping.ID"])
        if d is not None:
            g[r["Mapping.ID"]] = d
    return g


def split_ids(graphs, splits, k):
    tid = set(pd.read_csv(splits / f"repeat_{k}" / f"repeat_{k}-test_ids.csv")["Mapping.ID"])
    te = [m for m in graphs if m in tid]
    tr = [m for m in graphs if m not in tid]
    return tr, te


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="sage", choices=["sage", "gcn", "gat", "gin", "gps"])
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "structure_only_1063.csv")
    ap.add_argument("--splits", type=Path, default=ROOT / "splits" / "structure_only")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--tune-repeats", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--final-epochs", type=int, default=300)
    ap.add_argument("--final-patience", type=int, default=40)
    ap.add_argument("--fixed-config", type=Path, default=None,
                    help="skip the Optuna search and use this config JSON; "
                         "isolates the featurisation change from tuning")
    args = ap.parse_args()

    if args.fixed_config is None:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

    if args.out is None:
        args.out = ROOT / "results" / "structure_only" / f"{args.arch}_tuned"
    args.out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    graphs = load_graphs(args.data)
    in_dim = next(iter(graphs.values())).x.shape[1]
    edge_dim = next(iter(graphs.values())).edge_attr.shape[1]
    print(f"arch {args.arch} | device {device} | {len(graphs)} graphs | "
          f"atom dim {in_dim} | bond dim {edge_dim}")

    # inner folds built ONCE from the training rows of the first N repeats
    folds = []
    for k in range(1, args.tune_repeats + 1):
        tr, _ = split_ids(graphs, args.splits, k)
        y = [int(graphs[m].y) for m in tr]
        inner, val = train_test_split(tr, test_size=0.2, stratify=y, random_state=k)
        folds.append(([graphs[m] for m in inner], [graphs[m] for m in val], k))
    print(f"tuning on inner folds of repeats 1-{args.tune_repeats}; "
          f"no test row is seen during the search")

    def objective(trial):
        hh = trial.suggest_categorical("hidden_heads",
                                       ["64_4", "128_4", "256_4", "128_8", "256_8", "384_8"])
        hidden, heads = int(hh.split("_")[0]), int(hh.split("_")[1])
        cfg = dict(
            arch=args.arch, hidden=hidden, heads=heads,
            layers=trial.suggest_int("layers", 2, 5),
            dropout=trial.suggest_float("dropout", 0.0, 0.5),
            lr=trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True),
            batch_size=trial.suggest_categorical("batch_size", [32, 64, 128]),
            pool=trial.suggest_categorical("pool", list(POOLS)),
            jk=trial.suggest_categorical("jk", [True, False]),
        )
        aucs = []
        for inner, val, k in folds:
            _, auc = train_one(inner, val, in_dim, edge_dim, cfg, device,
                               seed=k, epochs=args.epochs, patience=args.patience)
            aucs.append(auc)
        trial.set_user_attr("cfg", cfg)
        return float(np.mean(aucs))

    if args.fixed_config is not None:
        cfg = json.loads(args.fixed_config.read_text())
        cfg["arch"] = args.arch
        print(f"fixed config, no search: {cfg}")
        best = None
    else:
      study = optuna.create_study(
          direction="maximize",
          sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=10),
          pruner=optuna.pruners.MedianPruner(n_warmup_steps=5))
      study.optimize(objective, n_trials=args.trials, show_progress_bar=False)
      best = study.best_trial
      cfg = best.user_attrs["cfg"]
      print(f"\nbest inner-val AUC {best.value:.4f} on trial {best.number}")
      print(json.dumps({k: v for k, v in cfg.items() if k != 'arch'}, indent=2))
      (args.out / "winning_config.json").write_text(json.dumps(cfg, indent=2))
      study.trials_dataframe().to_csv(args.out / "optuna_trials.csv", index=False)

    # ---- final: winning config on all 20 of their test sets ----------------
    print("\ntraining the winning config on all 20 repeats")
    log = []
    for k in range(1, 21):
        tr, te = split_ids(graphs, args.splits, k)
        y = [int(graphs[m].y) for m in tr]
        inner, val = train_test_split(tr, test_size=0.2, stratify=y, random_state=k)
        model, vauc = train_one([graphs[m] for m in inner], [graphs[m] for m in val],
                                in_dim, edge_dim, cfg, device, seed=k,
                                epochs=args.final_epochs, patience=args.final_patience)
        pv, yv, mv = predict(model, DataLoader([graphs[m] for m in val], batch_size=256), device)
        pt, yt, mt = predict(model, DataLoader([graphs[m] for m in te], batch_size=256), device)
        pd.DataFrame({"Mapping.ID": mt, "y": yt.astype(int), "p": pt}).to_csv(
            args.out / f"repeat_{k:02d}_test.csv", index=False)
        pd.DataFrame({"Mapping.ID": mv, "y": yv.astype(int), "p": pv}).to_csv(
            args.out / f"repeat_{k:02d}_trainoob.csv", index=False)
        tauc = roc_auc_score(yt, pt)
        log.append(dict(repeat=k, val_auc=round(vauc, 4), test_auc=round(tauc, 4),
                        threshold=round(youden(yv, pv), 4)))
        print(f"  repeat {k:2d}  val {vauc:.3f}  test {tauc:.3f}")

    lg = pd.DataFrame(log)
    lg.to_csv(args.out / "train_log.csv", index=False)
    print(f"\n{args.arch} tuned: test AUC {lg.test_auc.mean():.3f} "
          f"+/- {lg.test_auc.std(ddof=1):.3f} over 20 repeats")
    print(f"wrote {args.out}")
    print(f"\nnow: python3 python/score.py {args.out} --label '{args.arch} tuned'")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
