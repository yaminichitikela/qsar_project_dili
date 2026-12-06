#!/usr/bin/env python3
"""Property augmentation: our graph models on the EHP DILI arm, trained to
predict DILI *and* the 262 Tox21 assay readouts as auxiliary tasks.
"""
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

HYBRID = [Chem.rdchem.HybridizationType.SP, Chem.rdchem.HybridizationType.SP2,
          Chem.rdchem.HybridizationType.SP3, Chem.rdchem.HybridizationType.SP3D,
          Chem.rdchem.HybridizationType.SP3D2]
ATOMS = [6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14, 34, 11, 19, 20, 12, 26, 30, 29, 78]


def onehot(x, allowed):
    v = [0] * (len(allowed) + 1)
    v[allowed.index(x) if x in allowed else len(allowed)] = 1
    return v


def atom_features(a):
    # the simple feature set, which outperformed the richer one on this arm
    return (onehot(a.GetAtomicNum(), ATOMS)
            + onehot(a.GetTotalDegree(), [0, 1, 2, 3, 4, 5])
            + onehot(a.GetFormalCharge(), [-2, -1, 0, 1, 2])
            + onehot(a.GetTotalNumHs(), [0, 1, 2, 3, 4])
            + onehot(a.GetHybridization(), HYBRID)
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


class MultiTaskGraphNet(nn.Module):
    """One shared encoder, two heads: DILI (1 logit) and assays (n_aux logits)."""

    def __init__(self, in_dim, n_aux, arch="sage", hidden=128, layers=3, dropout=0.2):
        super().__init__()
        self.arch, self.dropout = arch, dropout
        self.inp = nn.Linear(in_dim, hidden) if arch == "gps" else nn.Identity()
        self.convs, self.bns = nn.ModuleList(), nn.ModuleList()
        d = hidden if arch == "gps" else in_dim
        for _ in range(layers):
            self.convs.append(make_conv(arch, d, hidden))
            self.bns.append(nn.BatchNorm1d(hidden))
            d = hidden
        self.dili_head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.aux_head = nn.Sequential(
            nn.Linear(2 * hidden, hidden), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden, n_aux))

    def encode(self, data):
        x, ei, batch = data.x, data.edge_index, data.batch
        x = self.inp(x)
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, ei, batch) if self.arch == "gps" else conv(x, ei)
            x = F.relu(bn(x))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=1)

    def forward(self, data):
        g = self.encode(data)
        return self.dili_head(g).squeeze(-1), self.aux_head(g)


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
        logit, _ = model(b)
        ps.append(torch.sigmoid(logit).cpu().numpy())
        ys.append(b.y.cpu().numpy())
        ms += list(b.mid)
    return np.concatenate(ps), np.concatenate(ys), ms


def train_one(tr_ds, va_ds, in_dim, n_aux, cfg, device, seed, epochs, patience):
    torch.manual_seed(seed); np.random.seed(seed)
    model = MultiTaskGraphNet(in_dim, n_aux, cfg["arch"], cfg["hidden"],
                              cfg["layers"], cfg["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    tl = DataLoader(tr_ds, batch_size=cfg["batch_size"], shuffle=True)
    vl = DataLoader(va_ds, batch_size=256)

    ytr = np.array([float(d.y) for d in tr_ds])
    pw = torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1),
                      dtype=torch.float, device=device)
    dili_crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    lam = cfg["lam"]

    best, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for b in tl:
            b = b.to(device)
            opt.zero_grad()
            logit, aux_logit = model(b)
            loss = dili_crit(logit, b.y)
            if lam > 0:
                m = b.aux_mask.view(-1, 1)                  # 1 where assays exist
                if m.sum() > 0:
                    aux_t = b.aux.view(aux_logit.shape)
                    per = F.binary_cross_entropy_with_logits(
                        aux_logit, aux_t, reduction="none")
                    loss = loss + lam * (per * m).sum() / (m.sum() * aux_logit.shape[1])
            loss.backward()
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


def build_graphs(n_aux_cols):
    lab = pd.read_csv(ROOT / "data" / "structure_only_1063.csv",
                      usecols=["Mapping.ID", "endpoint"])
    s1 = pd.read_excel(XLSX, "Excel Table S1", header=2)
    aux_cols = [c for c in s1.columns if str(c).startswith("tox21")]
    s1 = s1.rename(columns={"Mapping ID": "Mapping.ID"})
    df = lab.merge(s1[["Mapping.ID", "Structure"] + aux_cols], on="Mapping.ID", how="left")

    A = df[aux_cols]
    has_aux = A.notna().all(axis=1).to_numpy()
    Af = A.fillna(0.0).to_numpy(dtype=np.float32)

    graphs = {}
    for i, r in enumerate(df.itertuples(index=False)):
        mol = Chem.MolFromSmiles(r.Structure)
        if mol is None or mol.GetNumAtoms() == 0:
            continue
        x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)
        src, dst = [], []
        for b in mol.GetBonds():
            i0, j0 = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            src += [i0, j0]; dst += [j0, i0]
        if not src:
            src, dst = [0], [0]
        d = Data(x=x, edge_index=torch.tensor([src, dst], dtype=torch.long),
                 y=torch.tensor([float(r.endpoint)]))
        d.aux = torch.tensor(Af[i], dtype=torch.float).view(1, -1)
        d.aux_mask = torch.tensor([float(has_aux[i])])
        d.mid = getattr(r, "_0", None) or r[0]
        graphs[d.mid] = d
    return graphs, len(aux_cols), int(has_aux.sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="sage", choices=["sage", "gcn", "gat", "gin", "gps"])
    ap.add_argument("--lam", type=float, default=0.3,
                    help="auxiliary loss weight; 0 reproduces the single-task baseline")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--splits", type=Path, default=ROOT / "splits" / "structure_only")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.out is None:
        args.out = ROOT / "results" / "structure_only" / f"{args.arch}_mt_lam{args.lam}"
    args.out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    graphs, n_aux, n_with = build_graphs(None)
    in_dim = next(iter(graphs.values())).x.shape[1]
    print(f"arch {args.arch} | lam {args.lam} | device {device}")
    print(f"{len(graphs)} graphs | atom dim {in_dim} | {n_aux} auxiliary tasks | "
          f"{n_with} compounds carry assay labels")

    cfg = dict(arch=args.arch, hidden=args.hidden, layers=args.layers,
               dropout=args.dropout, lr=args.lr, wd=args.wd,
               batch_size=args.batch_size, lam=args.lam)

    log = []
    for k in range(1, 21):
        tid = set(pd.read_csv(args.splits / f"repeat_{k}" /
                              f"repeat_{k}-test_ids.csv")["Mapping.ID"])
        te_ids = [m for m in graphs if m in tid]
        tr_ids = [m for m in graphs if m not in tid]
        y = [int(graphs[m].y) for m in tr_ids]
        inner, val = train_test_split(tr_ids, test_size=0.2, stratify=y, random_state=k)

        # test compounds are absent from every training batch, so their assay
        # labels never enter the auxiliary loss
        model, vauc = train_one([graphs[m] for m in inner], [graphs[m] for m in val],
                                in_dim, n_aux, cfg, device, k, args.epochs, args.patience)

        pv, yv, mv = predict(model, DataLoader([graphs[m] for m in val], batch_size=256), device)
        pt, yt, mt = predict(model, DataLoader([graphs[m] for m in te_ids], batch_size=256), device)
        pd.DataFrame({"Mapping.ID": mt, "y": yt.astype(int), "p": pt}).to_csv(
            args.out / f"repeat_{k:02d}_test.csv", index=False)
        pd.DataFrame({"Mapping.ID": mv, "y": yv.astype(int), "p": pv}).to_csv(
            args.out / f"repeat_{k:02d}_trainoob.csv", index=False)
        tauc = roc_auc_score(yt, pt)
        n_aux_tr = int(sum(float(graphs[m].aux_mask) for m in inner))
        log.append(dict(repeat=k, val_auc=round(vauc, 4), test_auc=round(tauc, 4),
                        n_train=len(inner), n_train_with_aux=n_aux_tr,
                        threshold=round(youden(yv, pv), 4)))
        print(f"  repeat {k:2d}  val {vauc:.3f}  test {tauc:.3f}  "
              f"(aux labels on {n_aux_tr}/{len(inner)} train)")

    lg = pd.DataFrame(log)
    lg.to_csv(args.out / "train_log.csv", index=False)
    print(f"\n{args.arch} multitask lam={args.lam}: test AUC "
          f"{lg.test_auc.mean():.3f} +/- {lg.test_auc.std(ddof=1):.3f} over 20 repeats")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
