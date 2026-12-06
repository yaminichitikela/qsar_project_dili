#!/usr/bin/env python3
"""Graph transformers (Graphormer, GraphGPS) on the authors' own splits.

Usage:
    python3 -u python/run_transformers_structure_only.py       --arch graphormer --data data/structure_only_1063.csv       --splits splits/structure_only --out results/transformers/dili_graphormer
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # .../Rebuttal/EHP_tox21_dili
REBUTTAL = ROOT.parent                  # .../Rebuttal
XLSX = (REBUTTAL.parent / "liver" / "expandedtox21data" / "hp6c00052_si_002.xlsx")

# the manuscript's own modules, imported rather than copied
sys.path.insert(0, str(REBUTTAL / "DILI_assay_link"))
sys.path.insert(0, str(REBUTTAL / "DILI_split_protocols"))
from features import (ATOM_DIM, BOND_DIM, PE_DIM,  # noqa: E402
                      compute_laplacian_pe, mol_to_graph)
from gps_model import GraphGPSModel  # noqa: E402
from graphormer_true import (TrueGraphormer,  # noqa: E402
                             precompute_structural_encodings)

CONFIG_DIR = REBUTTAL / "DILI_split_protocols" / "configs"
CONFIG_FILE = {"graphormer": "Graphormer_s1_winning_config.json",
               "gps": "GraphGPS_s1_winning_config.json"}


# ── data ──────────────────────────────────────────────────────────────────────
def load_smiles() -> pd.Series:
    """Mapping.ID -> SMILES.

    Prefers data/smiles.csv, a verbatim two-column export of Excel Table S1
    written by tools/export_smiles.py. It exists so that a run can be shipped
    to a cluster without the 2 MB SI workbook and without the liver/ tree the
    workbook sits in; when it is absent the workbook is read directly, so
    behaviour on this machine is unchanged.
    """
    csv = ROOT / "data" / "smiles.csv"
    if csv.exists():
        smi = pd.read_csv(csv)
    else:
        smi = pd.read_excel(XLSX, "Excel Table S1", header=2)[["Mapping ID",
                                                               "Structure"]]
    return (smi.rename(columns={"Mapping ID": "Mapping.ID"})
               .set_index("Mapping.ID")["Structure"])


def add_rwse(g, walk_length: int):
    """Random-walk structural encoding, written onto g.pe as [N, walk_length]."""
    from torch_geometric.transforms import AddRandomWalkPE
    try:
        return AddRandomWalkPE(walk_length=walk_length, attr_name="pe")(g).pe
    except Exception:
        return torch.zeros(g.num_nodes, walk_length)


def build_graphs(arm_csv: Path, arch: str, pe_kind: str, verbose=True):
    """One PyG Data per compound, keyed by Mapping.ID, with whatever extra
    tensors the chosen architecture needs attached."""
    lab = pd.read_csv(arm_csv, usecols=["Mapping.ID", "endpoint"])
    smi = load_smiles()

    graphs, skipped = {}, 0
    t0 = time.time()
    for mid, y in zip(lab["Mapping.ID"], lab["endpoint"]):
        s = smi.get(mid)
        g = mol_to_graph(s, float(y)) if isinstance(s, str) else None
        if g is None or g.num_nodes == 0:
            skipped += 1
            continue
        if arch == "graphormer":
            spd, ep = precompute_structural_encodings(g)
            g.spd_flat, g.edgepath_flat = spd, ep
        else:
            if pe_kind == "lap":
                g.pe = compute_laplacian_pe(g, k=PE_DIM)
            elif pe_kind == "rwse":
                g.pe = add_rwse(g, PE_DIM)
            else:
                g.pe = torch.zeros(g.num_nodes, PE_DIM)
        graphs[mid] = g

    if verbose:
        n_at = [int(g.num_nodes) for g in graphs.values()]
        print(f"built {len(graphs)} graphs, skipped {skipped} unparseable "
              f"({time.time() - t0:.1f}s); atoms per molecule "
              f"min {min(n_at)} median {int(np.median(n_at))} max {max(n_at)}")
    return graphs


# ── model ─────────────────────────────────────────────────────────────────────
def make_model(arch, params, device):
    if arch == "graphormer":
        return TrueGraphormer(ATOM_DIM, hidden=params["hidden"],
                              num_heads=params["num_heads"],
                              num_layers=params["num_layers"],
                              dropout=params["dropout"]).to(device)
    return GraphGPSModel(ATOM_DIM, hidden=params["hidden"], pe_dim=PE_DIM,
                         num_heads=params["num_heads"],
                         num_layers=params["num_layers"],
                         dropout=params["dropout"],
                         sign_flip=params["sign_flip"]).to(device)


def forward(model, arch, batch):
    if arch == "graphormer":
        return model(batch.x, batch.edge_index, batch.edge_attr, batch.batch,
                     batch.spd_flat, batch.edgepath_flat)
    return model(batch.x, batch.edge_index, batch.edge_attr, batch.batch, batch.pe)


@torch.no_grad()
def predict(model, arch, loader, device):
    model.eval()
    ps, ys = [], []
    for b in loader:
        b = b.to(device)
        ps.append(torch.sigmoid(forward(model, arch, b)).cpu().numpy())
        ys.append(b.y.view(-1).cpu().numpy())
    return np.concatenate(ps), np.concatenate(ys)


def train_one(tr_ds, va_ds, arch, params, device, seed, epochs, patience):
    """Early stopping on an inner-validation AUC taken from the TRAINING fold
    only; the test fold is never seen during training."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = make_model(arch, params, device)
    opt = torch.optim.Adam(model.parameters(), lr=params["lr"],
                           weight_decay=params.get("weight_decay", 0.0))
    tl = DataLoader(tr_ds, batch_size=params["batch_size"], shuffle=True)
    vl = DataLoader(va_ds, batch_size=params["batch_size"])

    y_tr = np.array([float(d.y) for d in tr_ds])
    pw = torch.tensor(max((y_tr == 0).sum(), 1) / max((y_tr == 1).sum(), 1),
                      dtype=torch.float, device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)

    best, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for b in tl:
            b = b.to(device)
            opt.zero_grad()
            crit(forward(model, arch, b), b.y.view(-1)).backward()
            opt.step()
        pv, yv = predict(model, arch, vl, device)
        auc = roc_auc_score(yv, pv) if len(np.unique(yv)) > 1 else 0.5
        if auc > best:
            best, bad = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best


# ── driver ────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["graphormer", "gps"])
    ap.add_argument("--pe", default="lap", choices=["lap", "rwse", "none"])
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "structure_only_1063.csv")
    ap.add_argument("--splits", type=Path, default=ROOT / "splits" / "structure_only")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=64)
    # overrides; omitted values come from the manuscript's winning config
    ap.add_argument("--hidden", type=int)
    ap.add_argument("--layers", type=int)
    ap.add_argument("--heads", type=int)
    ap.add_argument("--dropout", type=float)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--wd", type=float)
    args = ap.parse_args()

    cfg = json.loads((CONFIG_DIR / CONFIG_FILE[args.arch]).read_text())
    params = dict(hidden=args.hidden or cfg["hidden"],
                  num_layers=args.layers or cfg["num_layers"],
                  num_heads=args.heads or cfg["num_heads"],
                  dropout=cfg["dropout"] if args.dropout is None else args.dropout,
                  lr=cfg["lr"] if args.lr is None else args.lr,
                  weight_decay=(cfg.get("weight_decay", 0.0) if args.wd is None
                                else args.wd),
                  batch_size=args.batch_size,
                  sign_flip=(args.pe == "lap"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = args.arch if args.arch == "graphormer" else f"gps_{args.pe}"
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"arch        : {args.arch}  (tag {tag})")
    print(f"pe          : {args.pe if args.arch == 'gps' else 'intrinsic (spatial+centrality+edge)'}")
    print(f"data        : {args.data}")
    print(f"splits      : {args.splits}")
    print(f"config      : {CONFIG_FILE[args.arch]}")
    print(f"params      : {params}")
    print(f"device      : {device}   atom_dim {ATOM_DIM} bond_dim {BOND_DIM}\n")

    graphs = build_graphs(args.data, args.arch, args.pe)

    rows = []
    for k in range(1, args.repeats + 1):
        tid_file = args.splits / f"repeat_{k}" / f"repeat_{k}-test_ids.csv"
        if not tid_file.exists():
            print(f"repeat {k}: missing {tid_file}, skipped")
            continue
        tid = set(pd.read_csv(tid_file)["Mapping.ID"])
        te_ids = [m for m in graphs if m in tid]
        tr_ids = [m for m in graphs if m not in tid]

        y_tr = [int(graphs[m].y) for m in tr_ids]
        inner, val = train_test_split(tr_ids, test_size=0.2, stratify=y_tr,
                                      random_state=k)
        t0 = time.time()
        model, val_auc = train_one([graphs[m] for m in inner],
                                   [graphs[m] for m in val],
                                   args.arch, params, device, seed=k,
                                   epochs=args.epochs, patience=args.patience)
        pt, yt = predict(model, args.arch,
                         DataLoader([graphs[m] for m in te_ids],
                                    batch_size=params["batch_size"]), device)
        te_auc = roc_auc_score(yt, pt)
        rows.append(dict(model=tag, repeat=k, val_auc=val_auc, test_auc=te_auc,
                         n_train=len(inner), n_val=len(val), n_test=len(te_ids)))
        pd.DataFrame({"Mapping.ID": te_ids, "y": yt, "p": pt}).to_csv(
            args.out / f"repeat_{k:02d}_test.csv", index=False)
        print(f"repeat {k:2d} | inner-val AUC {val_auc:.3f} | test AUC {te_auc:.3f}"
              f" | n_test {len(te_ids)} | {time.time() - t0:.0f}s")

    if not rows:
        print("no repeats ran")
        return 1
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "per_repeat.csv", index=False)
    a = df["test_auc"].to_numpy()
    print(f"\n{tag}: test AUC {a.mean():.3f} +/- {a.std(ddof=1):.3f} "
          f"over {len(a)} repeats  (min {a.min():.3f} max {a.max():.3f})")
    print(f"wrote {args.out / 'per_repeat.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
