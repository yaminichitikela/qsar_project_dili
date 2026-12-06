#!/usr/bin/env python3
"""Bridge called by R/graph_models_extension.R -- trains one graph model on one
of the authors' splits and returns a probability per test compound.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from sklearn.metrics import roc_auc_score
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

# the configuration that performed best on this arm; deliberately small, since
# a 500x capacity sweep showed anything larger does not help at this data size
CFG = dict(hidden=64, layers=2, dropout=0.2, lr=1e-3, wd=1e-4,
           batch_size=64, epochs=300, patience=40)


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


class GraphNet(nn.Module):
    def __init__(self, in_dim, arch, hidden, layers, dropout):
        super().__init__()
        self.arch, self.dropout = arch, dropout
        self.inp = nn.Linear(in_dim, hidden) if arch == "gps" else nn.Identity()
        self.convs, self.bns = nn.ModuleList(), nn.ModuleList()
        d = hidden if arch == "gps" else in_dim
        for _ in range(layers):
            self.convs.append(make_conv(arch, d, hidden))
            self.bns.append(nn.BatchNorm1d(hidden))
            d = hidden
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, data):
        x, ei, batch = data.x, data.edge_index, data.batch
        x = self.inp(x)
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, ei, batch) if self.arch == "gps" else conv(x, ei)
            x = F.relu(bn(x))
            x = F.dropout(x, p=self.dropout, training=self.training)
        g = torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=1)
        return self.head(g).squeeze(-1)


def mol_to_data(smiles, y, mid):
    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)
    src, dst = [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        src += [i, j]; dst += [j, i]
    if not src:
        src, dst = [0], [0]
    d = Data(x=x, edge_index=torch.tensor([src, dst], dtype=torch.long),
             y=torch.tensor([float(y)]))
    d.mid = mid
    return d


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ps, ms = [], []
    for b in loader:
        b = b.to(device)
        ps.append(torch.sigmoid(model(b)).cpu().numpy())
        ms += list(b.mid)
    return np.concatenate(ps), ms


def run_transformer(args, tr_tab, te_tab) -> int:
    """Graphormer / GraphGPS-with-PE, using the manuscript's own model code.

    Same contract as the light architectures above: train on the labelled
    training fold, return P(class 1) for the test Mapping.IDs. Hyperparameters
    come from the manuscript's winning configs, and the inner 80/20 split of the
    training fold does the early stopping, exactly as in the other runner.
    """
    import json

    sys.path.insert(0, str(HERE))
    import run_transformers_structure_only as T

    arch = "graphormer" if args.arch == "graphormer" else "gps"
    pe = {"graphormer": "lap", "gps_lap": "lap", "gps_rwse": "rwse"}[args.arch]

    cfg = json.loads((T.CONFIG_DIR / T.CONFIG_FILE[arch]).read_text())
    params = dict(hidden=cfg["hidden"], num_layers=cfg["num_layers"],
                  num_heads=cfg["num_heads"], dropout=cfg["dropout"],
                  lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 0.0),
                  batch_size=64, sign_flip=(pe == "lap"))

    # the arm CSV gives labels for every compound; the bridge must use only the
    # training fold's, so the test rows are rebuilt with a dummy label of 0
    graphs = T.build_graphs(args.data, arch, pe, verbose=False)
    tr_ids = [m for m in tr_tab["Mapping.ID"] if m in graphs]
    te_ids = [m for m in te_tab["Mapping.ID"] if m in graphs]
    lab = dict(zip(tr_tab["Mapping.ID"], tr_tab["endpoint"]))
    for m in tr_ids:
        graphs[m].y = torch.tensor([float(lab[m])])
    for m in te_ids:
        graphs[m].y = torch.tensor([0.0])
    if not tr_ids or not te_ids:
        sys.exit("no graphs built")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y_tr = [int(lab[m]) for m in tr_ids]
    inner, val = train_test_split(tr_ids, test_size=0.2, stratify=y_tr,
                                  random_state=args.seed)
    model, best = T.train_one([graphs[m] for m in inner],
                              [graphs[m] for m in val],
                              arch, params, device, seed=args.seed,
                              epochs=200, patience=30)
    pt, _ = T.predict(model, arch,
                      DataLoader([graphs[m] for m in te_ids],
                                 batch_size=params["batch_size"]), device)
    pd.DataFrame({"Mapping.ID": te_ids, "p": pt}).to_csv(args.out, index=False)
    print(f"{args.arch} seed {args.seed}: inner-val AUC {best:.4f}, "
          f"scored {len(te_ids)} test compounds")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True,
                    choices=["gcn", "gat", "gin", "sage", "gps",
                             "graphormer", "gps_lap", "gps_rwse"])
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    tr_tab = pd.read_csv(args.train)
    te_tab = pd.read_csv(args.test)
    if "endpoint" in te_tab.columns:
        sys.exit("the test file must not carry labels")

    if args.arch in ("graphormer", "gps_lap", "gps_rwse"):
        return run_transformer(args, tr_tab, te_tab)

    # SMILES come from the SI workbook, keyed by Mapping.ID
    smi = pd.read_excel(XLSX, "Excel Table S1", header=2)[["Mapping ID", "Structure"]]
    smi = smi.rename(columns={"Mapping ID": "Mapping.ID"}).set_index("Mapping.ID")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    def build(ids, labels=None):
        out = []
        for i, m in enumerate(ids):
            if m not in smi.index:
                continue
            y = 0.0 if labels is None else float(labels[i])
            d = mol_to_data(smi.loc[m, "Structure"], y, m)
            if d is not None:
                out.append(d)
        return out

    tr_all = build(tr_tab["Mapping.ID"].tolist(), tr_tab["endpoint"].tolist())
    te_ds = build(te_tab["Mapping.ID"].tolist())
    if not tr_all or not te_ds:
        sys.exit("no graphs built")

    in_dim = tr_all[0].x.shape[1]
    ytr = [int(d.y) for d in tr_all]
    inner, val = train_test_split(range(len(tr_all)), test_size=0.2,
                                  stratify=ytr, random_state=args.seed)
    tr_ds = [tr_all[i] for i in inner]
    va_ds = [tr_all[i] for i in val]

    model = GraphNet(in_dim, args.arch, CFG["hidden"], CFG["layers"],
                     CFG["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=CFG["lr"], weight_decay=CFG["wd"])
    tl = DataLoader(tr_ds, batch_size=CFG["batch_size"], shuffle=True)
    vl = DataLoader(va_ds, batch_size=256)
    yv_true = np.array([float(d.y) for d in va_ds])
    yi = np.array([float(d.y) for d in tr_ds])
    pw = torch.tensor((yi == 0).sum() / max((yi == 1).sum(), 1),
                      dtype=torch.float, device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)

    best, best_state, bad = -1.0, None, 0
    for _ in range(CFG["epochs"]):
        model.train()
        for b in tl:
            b = b.to(device)
            opt.zero_grad()
            crit(model(b), b.y).backward()
            opt.step()
        pv, _ = predict(model, vl, device)
        auc = roc_auc_score(yv_true, pv) if len(np.unique(yv_true)) > 1 else 0.5
        if auc > best:
            best, bad = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= CFG["patience"]:
                break
    model.load_state_dict(best_state)

    pt, mt = predict(model, DataLoader(te_ds, batch_size=256), device)
    pd.DataFrame({"Mapping.ID": mt, "p": pt}).to_csv(args.out, index=False)
    print(f"{args.arch} seed {args.seed}: inner-val AUC {best:.4f}, "
          f"scored {len(mt)} test compounds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
