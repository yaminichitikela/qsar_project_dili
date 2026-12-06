#!/usr/bin/env python3
"""Fingerprint + graph hybrid on the EHP arms, using the authors' own splits."""
from __future__ import annotations

import argparse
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
from torch_geometric.nn import (GATConv, GCNConv, GINConv, GPSConv, SAGEConv,
                                global_max_pool, global_mean_pool)

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
XLSX = ROOT.parent.parent / "liver" / "expandedtox21data" / "hp6c00052_si_002.xlsx"

HYBRID_T = [Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
            Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
            Chem.rdchem.HybridizationType.SP3D2]
ATOMS = [6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14, 34, 11, 19, 20, 12, 26, 30, 29, 78]


def onehot(x, allowed):
    v = [0] * (len(allowed) + 1)
    v[allowed.index(x) if x in allowed else len(allowed)] = 1
    return v


def atom_features(a):
    return (onehot(a.GetAtomicNum(), ATOMS)
            + onehot(a.GetTotalDegree(), [0, 1, 2, 3, 4, 5])
            + onehot(a.GetFormalCharge(), [-2, -1, 0, 1, 2])
            + onehot(a.GetTotalNumHs(), [0, 1, 2, 3, 4])
            + onehot(a.GetHybridization(), HYBRID_T)
            + [float(a.GetIsAromatic()), float(a.IsInRing()), a.GetMass() * 0.01])


def make_conv(arch, d_in, d_out):
    if arch == "sage":
        return SAGEConv(d_in, d_out, aggr="mean")
    if arch == "gcn":
        return GCNConv(d_in, d_out)
    if arch == "gat":
        return GATConv(d_in, d_out // 4, heads=4, concat=True)
    if arch == "gin":
        mlp = nn.Sequential(nn.Linear(d_in, d_out), nn.ReLU(), nn.Linear(d_out, d_out))
        return GINConv(mlp, train_eps=True)
    if arch == "gps":
        mlp = nn.Sequential(nn.Linear(d_out, d_out), nn.ReLU(), nn.Linear(d_out, d_out))
        return GPSConv(d_out, GINConv(mlp, train_eps=True), heads=4,
                       dropout=0.2, attn_type="multihead")
    raise ValueError(arch)


class HybridNet(nn.Module):
    def __init__(self, in_dim, n_bits, arch="sage", hidden=64, layers=2,
                 dropout=0.2, fp_dim=128, mode="hybrid"):
        super().__init__()
        self.arch, self.dropout, self.mode = arch, dropout, mode
        d_cat = 0

        if mode in ("hybrid", "graph"):
            self.inp = nn.Linear(in_dim, hidden) if arch == "gps" else nn.Identity()
            self.convs, self.bns = nn.ModuleList(), nn.ModuleList()
            d = hidden if arch == "gps" else in_dim
            for _ in range(layers):
                self.convs.append(make_conv(arch, d, hidden))
                self.bns.append(nn.BatchNorm1d(hidden))
                d = hidden
            d_cat += 2 * hidden

        if mode in ("hybrid", "fp"):
            self.fp_branch = nn.Sequential(
                nn.Linear(n_bits, fp_dim), nn.ReLU(), nn.Dropout(dropout))
            d_cat += fp_dim

        self.head = nn.Sequential(nn.Linear(d_cat, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, data):
        parts = []
        if self.mode in ("hybrid", "graph"):
            x, ei, batch = data.x, data.edge_index, data.batch
            x = self.inp(x)
            for conv, bn in zip(self.convs, self.bns):
                x = conv(x, ei, batch) if self.arch == "gps" else conv(x, ei)
                x = F.relu(bn(x))
                x = F.dropout(x, p=self.dropout, training=self.training)
            parts += [global_mean_pool(x, batch), global_max_pool(x, batch)]
        if self.mode in ("hybrid", "fp"):
            fp = data.fp.view(data.num_graphs, -1)
            parts.append(self.fp_branch(fp))
        return self.head(torch.cat(parts, dim=1)).squeeze(-1)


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


def train_one(tr_ds, va_ds, in_dim, n_bits, cfg, device, seed, epochs, patience):
    torch.manual_seed(seed); np.random.seed(seed)
    model = HybridNet(in_dim, n_bits, cfg["arch"], cfg["hidden"], cfg["layers"],
                      cfg["dropout"], cfg["fp_dim"], cfg["mode"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    tl = DataLoader(tr_ds, batch_size=cfg["batch_size"], shuffle=True)
    vl = DataLoader(va_ds, batch_size=256)
    ytr = np.array([float(d.y) for d in tr_ds])
    pw = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1),
                      dtype=torch.float, device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)

    best, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for b in tl:
            b = b.to(device)
            opt.zero_grad()
            crit(model(b), b.y).backward()
            opt.step()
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="sage", choices=["sage", "gcn", "gat", "gin", "gps"])
    ap.add_argument("--mode", default="hybrid", choices=["hybrid", "graph", "fp"])
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "structure_only_1063.csv")
    ap.add_argument("--splits", type=Path, default=ROOT / "splits" / "structure_only")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--fp-dim", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=300)
    # which tabular columns feed the non-graph branch: bits = ECFP4 (V*),
    # assay = tox21.*, both = all.
    ap.add_argument("--tab-cols", default="bits", choices=["bits", "assay", "both"])
    # average probabilities over this many independent fits per repeat, which
    # is the same seed ensembling the nested graph runs use
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--patience", type=int, default=40)
    args = ap.parse_args()

    tag = f"{args.arch}_{args.mode}"
    if args.mode != "graph":
        tag += f"_{args.tab_cols}"
    if args.out is None:
        args.out = args.data.parent.parent / "results" / "hybrid" / tag
    args.out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    tab = pd.read_csv(args.data)
    v_cols = [c for c in tab.columns if c.startswith("V")]
    a_cols = [c for c in tab.columns if c.startswith("tox21.")]
    bit_cols = {"bits": v_cols, "assay": a_cols,
                "both": a_cols + v_cols}[args.tab_cols]
    if args.mode != "graph" and not bit_cols:
        raise SystemExit(f"--tab-cols {args.tab_cols} selected no columns in {args.data}")
    smi = pd.read_excel(XLSX, "Excel Table S1", header=2)[["Mapping ID", "Structure"]]
    smi = smi.rename(columns={"Mapping ID": "Mapping.ID"})
    df = tab.merge(smi, on="Mapping.ID", how="left")

    FP = df[bit_cols].to_numpy(dtype=np.float32)
    graphs = {}
    for i, r in enumerate(df.itertuples(index=False)):
        mol = Chem.MolFromSmiles(r.Structure)
        if mol is None or mol.GetNumAtoms() == 0:
            continue
        x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)
        src, dst = [], []
        for b in mol.GetBonds():
            a0, b0 = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            src += [a0, b0]; dst += [b0, a0]
        if not src:
            src, dst = [0], [0]
        d = Data(x=x, edge_index=torch.tensor([src, dst], dtype=torch.long),
                 y=torch.tensor([float(r.endpoint)]))
        d.fp = torch.tensor(FP[i]).view(1, -1)
        d.mid = r[0]
        graphs[d.mid] = d

    in_dim = next(iter(graphs.values())).x.shape[1]
    n_bits = len(bit_cols)
    print(f"{tag} | {len(graphs)} graphs | atom dim {in_dim} | "
          f"{n_bits} {args.tab_cols} cols | {args.seeds} seeds | {device}")

    cfg = dict(arch=args.arch, mode=args.mode, hidden=args.hidden,
               layers=args.layers, dropout=args.dropout, fp_dim=args.fp_dim,
               lr=args.lr, wd=args.wd, batch_size=args.batch_size)

    log = []
    for k in range(1, args.repeats + 1):
        tid = set(pd.read_csv(args.splits / f"repeat_{k}" /
                              f"repeat_{k}-test_ids.csv")["Mapping.ID"])
        te_ids = [m for m in graphs if m in tid]
        tr_ids = [m for m in graphs if m not in tid]
        y = [int(graphs[m].y) for m in tr_ids]
        inner, val = train_test_split(tr_ids, test_size=0.2, stratify=y, random_state=k)

        vl = DataLoader([graphs[m] for m in val], batch_size=256)
        tl = DataLoader([graphs[m] for m in te_ids], batch_size=256)
        pvs, pts, vaucs = [], [], []
        for s_i in range(args.seeds):
            model, vauc = train_one([graphs[m] for m in inner], [graphs[m] for m in val],
                                    in_dim, n_bits, cfg, device, 1000 * s_i + k,
                                    args.epochs, args.patience)
            pv, yv, mv = predict(model, vl, device)
            pt, yt, mt = predict(model, tl, device)
            pvs.append(pv); pts.append(pt); vaucs.append(vauc)
        pv, pt = np.mean(pvs, axis=0), np.mean(pts, axis=0)
        vauc = float(np.mean(vaucs))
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
    sd = lg.test_auc.std(ddof=1) if len(lg) > 1 else float("nan")
    print(f"\n{tag}: test AUC {lg.test_auc.mean():.3f} +/- {sd:.3f} "
          f"over {len(lg)} repeats")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
