#!/usr/bin/env python3
"""GraphSAGE on the structure-only DILI arm, on the authors' own splits."""
from __future__ import annotations

import argparse
import sys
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
from torch_geometric.nn import (GATConv, GCNConv, GINConv, GPSConv, SAGEConv,
                                global_add_pool, global_max_pool,
                                global_mean_pool)

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# ---------------------------------------------------------------- featurisation
HYBRID = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
ATOMS = [6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14, 34, 11, 19, 20, 12, 26, 30, 29, 78]


def onehot(x, allowed):
    v = [0] * (len(allowed) + 1)
    v[allowed.index(x) if x in allowed else len(allowed)] = 1
    return v


def atom_features(a: Chem.Atom) -> list[float]:
    return (
        onehot(a.GetAtomicNum(), ATOMS)
        + onehot(a.GetTotalDegree(), [0, 1, 2, 3, 4, 5])
        + onehot(a.GetFormalCharge(), [-2, -1, 0, 1, 2])
        + onehot(a.GetTotalNumHs(), [0, 1, 2, 3, 4])
        + onehot(a.GetHybridization(), HYBRID)
        + [float(a.GetIsAromatic()), float(a.IsInRing()), a.GetMass() * 0.01]
    )


def mol_to_data(smiles: str, y: int, mid: str) -> Data | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)
    src, dst = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        src += [i, j]
        dst += [j, i]
    if not src:  # single-atom molecule: self-loop so message passing is defined
        src, dst = [0], [0]
    ei = torch.tensor([src, dst], dtype=torch.long)
    d = Data(x=x, edge_index=ei, y=torch.tensor([float(y)]))
    d.mid = mid
    return d


# ---------------------------------------------------------------------- model
def make_conv(arch: str, d_in: int, d_out: int):
    """One message-passing layer of the requested architecture.

    GPS is the GraphGPS block: a local message-passing conv (GINE-style here,
    using GIN since our edges carry no features) wrapped together with global
    self-attention, which is what distinguishes a graph transformer from a
    plain GNN -- every atom can attend to every other atom, not just its
    bonded neighbours.
    """
    if arch == "sage":
        return SAGEConv(d_in, d_out, aggr="mean")
    if arch == "gcn":
        return GCNConv(d_in, d_out)
    if arch == "gat":
        # 4 heads, concatenated back to d_out so layer widths stay comparable
        assert d_out % 4 == 0, "hidden must be divisible by 4 for GAT"
        return GATConv(d_in, d_out // 4, heads=4, concat=True)
    if arch == "gin":
        mlp = nn.Sequential(nn.Linear(d_in, d_out), nn.ReLU(),
                            nn.Linear(d_out, d_out))
        return GINConv(mlp, train_eps=True)
    if arch == "gps":
        mlp = nn.Sequential(nn.Linear(d_out, d_out), nn.ReLU(),
                            nn.Linear(d_out, d_out))
        return GPSConv(d_out, GINConv(mlp, train_eps=True), heads=4,
                       dropout=0.2, attn_type="multihead")
    raise ValueError(f"unknown architecture: {arch}")


class GraphNet(nn.Module):
    def __init__(self, in_dim: int, arch: str = "sage", hidden: int = 128,
                 layers: int = 3, dropout: float = 0.2):
        super().__init__()
        self.arch = arch
        # GPSConv keeps its channel count fixed, so project to `hidden` first
        self.inp = nn.Linear(in_dim, hidden) if arch == "gps" else nn.Identity()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        d = hidden if arch == "gps" else in_dim
        for _ in range(layers):
            self.convs.append(make_conv(arch, d, hidden))
            self.bns.append(nn.BatchNorm1d(hidden))
            d = hidden
        self.dropout = dropout
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1),
        )

    def forward(self, data):
        x, ei, batch = data.x, data.edge_index, data.batch
        x = self.inp(x)
        for conv, bn in zip(self.convs, self.bns):
            # GPSConv needs the batch vector so its attention stays within a
            # molecule rather than crossing the mini-batch
            x = conv(x, ei, batch) if self.arch == "gps" else conv(x, ei)
            x = F.relu(bn(x))
            x = F.dropout(x, p=self.dropout, training=self.training)
        g = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=1)
        return self.head(g).squeeze(-1)


def youden_threshold(y, p) -> float:
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    best = np.flatnonzero(j == j.max())
    return float(thr[best[-1]])


@torch.no_grad()
def predict(model, loader, device) -> tuple[np.ndarray, np.ndarray, list[str]]:
    model.eval()
    ps, ys, ms = [], [], []
    for batch in loader:
        batch = batch.to(device)
        ps.append(torch.sigmoid(model(batch)).cpu().numpy())
        ys.append(batch.y.cpu().numpy())
        ms += list(batch.mid)
    return np.concatenate(ps), np.concatenate(ys), ms


def train_one(train_ds, val_ds, in_dim, device, epochs, patience, lr, seed,
              arch="sage", hidden=128, layers=3, dropout=0.2, wd=1e-5):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GraphNet(in_dim, arch=arch, hidden=hidden, layers=layers,
                     dropout=dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    tl = DataLoader(train_ds, batch_size=64, shuffle=True)
    vl = DataLoader(val_ds, batch_size=256)

    # class weighting, since the arm is 536/527 but inner folds drift slightly
    ytr = np.array([float(d.y) for d in train_ds])
    pw = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), dtype=torch.float,
                      device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)

    best_auc, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for batch in tl:
            batch = batch.to(device)
            opt.zero_grad()
            loss = crit(model(batch), batch.y)
            loss.backward()
            opt.step()
        pv, yv, _ = predict(model, vl, device)
        auc = roc_auc_score(yv, pv) if len(np.unique(yv)) > 1 else 0.5
        if auc > best_auc:
            best_auc, bad = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, best_auc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "structure_only_1063.csv")
    ap.add_argument("--smiles", type=Path, default=None,
                    help="Mapping.ID -> SMILES table; defaults to the SI workbook")
    ap.add_argument("--splits", type=Path, default=ROOT / "splits" / "structure_only")
    ap.add_argument("--arch", default="sage",
                    choices=["sage", "gcn", "gat", "gin", "gps"])
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    if args.out is None:
        args.out = ROOT / "results" / "structure_only" / args.arch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"arch: {args.arch}   device: {device}   torch {torch.__version__}")

    # labels from the arm we already built, SMILES from the SI workbook
    lab = pd.read_csv(args.data, usecols=["Mapping.ID", "endpoint"])
    xlsx = (ROOT.parent.parent / "liver" / "expandedtox21data" / "hp6c00052_si_002.xlsx")
    smi = pd.read_excel(xlsx, "Excel Table S1", header=2)[["Mapping ID", "Structure"]]
    smi = smi.rename(columns={"Mapping ID": "Mapping.ID"})
    df = lab.merge(smi, on="Mapping.ID", how="left")
    if df["Structure"].isna().any():
        sys.exit("some compounds have no SMILES")

    graphs = {}
    for _, r in df.iterrows():
        d = mol_to_data(r["Structure"], int(r["endpoint"]), r["Mapping.ID"])
        if d is not None:
            graphs[r["Mapping.ID"]] = d
    in_dim = next(iter(graphs.values())).x.shape[1]
    print(f"graphs: {len(graphs)}/{len(df)}   atom feature dim: {in_dim}")

    args.out.mkdir(parents=True, exist_ok=True)
    log = []

    for k in range(1, 21):
        tid_file = args.splits / f"repeat_{k}" / f"repeat_{k}-test_ids.csv"
        if not tid_file.exists():
            sys.exit(f"missing split file {tid_file} -- run the R split script first")
        test_ids = set(pd.read_csv(tid_file)["Mapping.ID"])

        te_ids = [m for m in graphs if m in test_ids]
        tr_ids = [m for m in graphs if m not in test_ids]
        ytr = [int(graphs[m].y) for m in tr_ids]

        # inner stratified 80/20, carved from the TRAINING fold only
        in_ids, va_ids = train_test_split(
            tr_ids, test_size=0.2, stratify=ytr, random_state=k)

        model, val_auc = train_one(
            [graphs[m] for m in in_ids], [graphs[m] for m in va_ids],
            in_dim, device, args.epochs, args.patience, args.lr, seed=k,
            arch=args.arch, hidden=args.hidden, layers=args.layers,
            dropout=args.dropout, wd=args.wd)

        pv, yv, mv = predict(model, DataLoader([graphs[m] for m in va_ids],
                                               batch_size=256), device)
        pt, yt, mt = predict(model, DataLoader([graphs[m] for m in te_ids],
                                               batch_size=256), device)
        test_auc = roc_auc_score(yt, pt)

        # "trainoob" is the filename score.py looks for when picking a
        # training-fold threshold; here it holds the inner-validation fold
        pd.DataFrame({"Mapping.ID": mt, "y": yt.astype(int), "p": pt}).to_csv(
            args.out / f"repeat_{k:02d}_test.csv", index=False)
        pd.DataFrame({"Mapping.ID": mv, "y": yv.astype(int), "p": pv}).to_csv(
            args.out / f"repeat_{k:02d}_trainoob.csv", index=False)

        thr = youden_threshold(yv, pv)
        log.append({"repeat": k, "n_train": len(in_ids), "n_val": len(va_ids),
                    "n_test": len(te_ids), "val_auc": round(val_auc, 4),
                    "test_auc": round(test_auc, 4), "val_threshold": round(thr, 4)})
        print(f"repeat {k:2d} | inner {len(in_ids):4d} / val {len(va_ids):3d} / "
              f"test {len(te_ids):4d} | val AUC {val_auc:.3f} | test AUC {test_auc:.3f}")

    lg = pd.DataFrame(log)
    lg.to_csv(args.out / "train_log.csv", index=False)
    print(f"\ntest AUC over 20 repeats: {lg.test_auc.mean():.3f} "
          f"+/- {lg.test_auc.std(ddof=1):.3f}")
    print(f"wrote probabilities + train_log.csv to {args.out}")
    print("\nnow run:  python3 python/score.py "
          f"{args.out} --label {args.arch}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
