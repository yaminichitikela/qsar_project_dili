"""Shared pieces for running the manuscript's graph models under the EHP
authors' evaluation protocol.

WARNING: ANY RUN THAT REPRODUCES A PROTOCOL STEP IS INFLATED BY CONSTRUCTION.
It exists so the comparison against Table S3 can be made in both directions,
and must always be labelled "under the authors' protocol". The honest
numbers come from run_hybrid.py / tune_graph_nested.py.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REBUTTAL = ROOT.parent
sys.path.insert(0, str(REBUTTAL / "DILI_assay_link"))
sys.path.insert(0, str(REBUTTAL / "DILI_split_protocols"))

from features import (ATOM_DIM, BOND_DIM, PE_DIM,          # noqa: E402
                      atom_graph_to_bond_graph, compute_laplacian_pe,
                      mol_to_graph)
from gnn_model import MolGNN                                # noqa: E402
from gps_model import GraphGPSModel                         # noqa: E402
from graphormer_true import (TrueGraphormer,                # noqa: E402
                             precompute_structural_encodings)
from mvgnn_model import (MVGNNCross, make_paired_loader,     # noqa: E402
                         mvgnn_loss)

GNN_MODELS = ["gcn", "gat", "gin", "sage"]
GT_MODELS = ["graphormer", "gps_lap", "gps_rwse"]
ALL_MODELS = GNN_MODELS + ["mvgnn"] + GT_MODELS
# --protocol carries the two evaluation steps of the authors' protocol; the
# feature-selection step is chosen with --select-scope, which has an honest
# per-fold counterpart.
PROTOCOL_STEPS = {"earlystop", "threshold"}

# the manuscript's own Optuna-selected configuration per family, so a run
# under the authors' protocol is not also a run with hyperparameters we chose
CONFIG_DIR = REBUTTAL / "DILI_split_protocols" / "configs"
CONFIG_FILE = {"gcn": "GCN_s1_winning_config.json",
               "gat": "GAT_s1_winning_config.json",
               "gin": "GIN_s1_winning_config.json",
               "sage": "SAGE_s1_winning_config.json",
               "mvgnn": "MVGNN_s1_winning_config.json",
               "graphormer": "Graphormer_s1_winning_config.json",
               "gps_lap": "GraphGPS_s1_winning_config.json",
               "gps_rwse": "GraphGPS_s1_winning_config.json"}

ARM_POOL = {"structure": "bits",
            "assay_new_structure": "both", "assay_old_structure": "both",
            "assay_new_only": "assay", "assay_old_only": "assay"}


# ---------------------------------------------------------------------------
# hyperparameter ranges, searched inside each repeat's training fold so no
# test compound influences the choice.

SEARCH_SPACE = {
    "common": dict(lr=(1e-4, 3e-3),              # log-uniform
                   dropout=(0.10, 0.50),         # uniform
                   weight_decay=(1e-6, 1e-3),    # log-uniform
                   batch_size=[32, 64],
                   max_epochs=[150, 300],
                   patience=[20, 40]),
    "gcn":  dict(hidden=[64, 128, 256, 384], layers=[2, 3, 4, 5], heads=[4]),
    "gat":  dict(hidden=[64, 128, 256, 384], layers=[2, 3, 4, 5], heads=[4, 8]),
    "gin":  dict(hidden=[64, 128, 256, 384], layers=[2, 3, 4, 5], heads=[4]),
    "sage": dict(hidden=[64, 128, 256, 384], layers=[2, 3, 4, 5], heads=[4]),
    "mvgnn": dict(hidden=[128, 256], layers=[3, 4], heads=[4],
                  lam=(0.10, 1.00)),
    "graphormer": dict(hidden=[128, 256], layers=[3, 4, 5], heads=[4, 8]),
    "gps_lap": dict(hidden=[128, 256, 384], layers=[3, 4], heads=[4, 8]),
    "gps_rwse": dict(hidden=[128, 256, 384], layers=[3, 4], heads=[4, 8]),
}


def sample_candidates(model: str, n: int, seed: int = 20260101) -> list[dict]:
    """n configurations drawn from the family's ranges with a fixed RNG.

    Fixed seed so a cluster task reproduces the same candidate list without
    sharing state, and so the search is auditable rather than opaque.
    Graphormer and GraphGPS require hidden % heads == 0, which is enforced
    here rather than discovered as a crash mid-run.
    """
    import random
    rng = random.Random(f"{seed}:{model}")
    c, fam = SEARCH_SPACE["common"], SEARCH_SPACE[model]
    out, seen = [], set()
    guard = 0
    while len(out) < n and guard < 2000:
        guard += 1
        heads = rng.choice(fam["heads"])
        hidden = rng.choice(fam["hidden"])
        if model in ("graphormer", "gps_lap", "gps_rwse") and hidden % heads:
            continue
        cfg = dict(hidden=hidden, heads=heads,
                   layers=rng.choice(fam["layers"]),
                   dropout=round(rng.uniform(*c["dropout"]), 4),
                   lr=round(10 ** rng.uniform(*map(__import__("math").log10,
                                                   c["lr"])), 8),
                   weight_decay=round(10 ** rng.uniform(
                       *map(__import__("math").log10, c["weight_decay"])), 10),
                   batch_size=rng.choice(c["batch_size"]),
                   max_epochs=rng.choice(c["max_epochs"]),
                   patience=rng.choice(c["patience"]),
                   lam=(round(rng.uniform(*fam["lam"]), 4)
                        if "lam" in fam else 1.0))
        key = tuple(sorted(cfg.items()))
        if key in seen:
            continue
        seen.add(key)
        out.append(cfg)
    if len(out) < n:
        raise SystemExit(f"could only build {len(out)}/{n} candidates for {model}")
    return out


def load_manuscript_config(model: str) -> dict:
    """Normalise one winning-config JSON onto our cfg keys.

    The files use different spellings per family -- n_layers vs num_layers,
    wd vs weight_decay -- and GraphGPS carries no weight decay at all, so the
    mapping is explicit rather than a blind dict update.
    """
    import json
    f = CONFIG_DIR / CONFIG_FILE[model]
    if not f.exists():
        raise SystemExit(f"missing manuscript config {f}")
    c = json.loads(f.read_text())
    out = dict(hidden=c["hidden"],
               layers=c.get("n_layers", c.get("num_layers")),
               heads=c.get("num_heads", c.get("heads", 4)),
               dropout=c["dropout"],
               lr=c["lr"],
               weight_decay=c.get("weight_decay", c.get("wd", 0.0)),
               lam=c.get("lam", 1.0))
    if out["layers"] is None:
        raise SystemExit(f"{f.name} has neither n_layers nor num_layers")
    out["_source"] = CONFIG_FILE[model]
    return out


@dataclass
class Arm:
    name: str
    endpoint: str          # "DILI" | "DICT"
    pool: str              # "bits" | "assay" | "both"
    data: Path
    splits: Path
    selection: Path


def resolve_arm(name: str, endpoint: str) -> Arm:
    if name not in ARM_POOL:
        raise SystemExit(f"unknown arm {name!r}; choose from {sorted(ARM_POOL)}")
    ep = endpoint.upper()
    if ep not in ("DILI", "DICT"):
        raise SystemExit(f"endpoint must be DILI or DICT, got {endpoint!r}")
    lc = ep.lower()
    if name == "structure":
        data = ROOT / "data" / ("structure_only_1063.csv" if ep == "DILI"
                                else "structure_only_dict.csv")
        splits = ROOT / "splits" / ("structure_only" if ep == "DILI"
                                    else "structure_only_dict")
    else:
        panel = "new" if "new" in name else "old"
        data = ROOT / "data" / f"assay_{panel}_structure_{lc}.csv"
        splits = ROOT / "splits" / f"assay_{panel}_{lc}"
    sel = ROOT / "data" / f"selection_{ep}_{name}.csv"
    for p in (data, splits):
        if not p.exists():
            raise SystemExit(f"missing input for arm {name}/{ep}: {p}")
    return Arm(name, ep, ARM_POOL[name], data, splits, sel)


def pool_columns(tab: pd.DataFrame, pool: str) -> list[str]:
    bits = [c for c in tab.columns if c.startswith("V") and c[1:].isdigit()]
    assay = [c for c in tab.columns if c.startswith("tox21.")]
    cols = {"bits": bits, "assay": assay, "both": assay + bits}[pool]
    if not cols:
        raise SystemExit(f"pool {pool!r} matched no columns")
    return cols


def pick_features(sel: pd.DataFrame, method: str, cutoff: float,
                  pool: list[str]) -> list[str]:
    """The authors' four selectors, applied to full-dataset statistics."""
    s = sel[sel.feature.isin(pool)]
    if method == "none":
        return list(pool)
    if method == "fisher":
        keep = s.feature[s.pvalue <= cutoff]
    elif method == "auc":
        keep = s.feature[s.auc >= cutoff]
    elif method in ("xgboost", "rf"):
        col = "gain_rank" if method == "xgboost" else "gini_rank"
        keep = s.dropna(subset=[col]).nsmallest(int(cutoff), col).feature
    else:
        raise SystemExit(f"unknown selection method {method!r}")
    # preserve the pool's column order so `extra` is reproducible run to run
    chosen = set(keep)
    return [c for c in pool if c in chosen]


# ----------------------------------------------------------------------------
# graph building: one canonical featurisation for every family

# ---------------------------------------------------------------------------
# full-data selection projected onto the graph: mark the ECFP4 substructures their
# full-data selection picked.  Extra atom features:
#   0  centre of >=1 selected on-bit   1  count of those bits (clipped, scaled)
#   2  strongest selection score       3  inside a selected bit's environment
# Channel 2 is graded because the binary channels saturate at 160 bits.

ANNOT_DIM = 4
_MORGAN = None


def _morgan_gen():
    global _MORGAN
    if _MORGAN is None:
        from rdkit.Chem import rdFingerprintGenerator
        # radius 2 / 1024 bits, identical to prep_structure_only.py, verified
        # to reproduce the stored V-columns bit for bit on all 1063 compounds
        _MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    return _MORGAN


def annotate_selected_substructures(mol, sel_bits, bit_score=None):
    """[n_atoms, ANNOT_DIM] marking the selected substructures on this molecule.

    sel_bits   zero-based Morgan bit indices their selection picked
    bit_score  optional {bit: strength in [0,1]} from their own statistic
    """
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator
    n = mol.GetNumAtoms()
    out = torch.zeros(n, ANNOT_DIM)
    if not sel_bits:
        return out
    bit_score = bit_score or {}
    ao = rdFingerprintGenerator.AdditionalOutput()
    ao.AllocateBitInfoMap()
    _morgan_gen().GetFingerprintAsNumPy(mol, additionalOutput=ao)
    for bit, envs in ao.GetBitInfoMap().items():
        if bit not in sel_bits:
            continue
        sc = float(bit_score.get(bit, 1.0))
        for centre, radius in envs:
            out[centre, 0] = 1.0
            out[centre, 1] += 1.0
            out[centre, 2] = max(float(out[centre, 2]), sc)
            out[centre, 3] = 1.0
            if radius > 0:
                env = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, centre)
                for bid in env:
                    b = mol.GetBondWithIdx(bid)
                    out[b.GetBeginAtomIdx(), 3] = 1.0
                    out[b.GetEndAtomIdx(), 3] = 1.0
    out[:, 1] = (out[:, 1] / 5.0).clamp(max=1.0)
    return out


def bit_strengths(sel: pd.DataFrame, method: str, feats: list[str]) -> dict:
    """{bit index: strength in [0,1]} from THEIR selection statistic.

    Ranked selectors give 1 to the top-ranked bit and decay linearly; Fisher
    uses -log10(p) and single-feature AUC uses (auc - 0.5), each scaled by the
    maximum over the selected set so the channel is comparable across cells.
    """
    import numpy as np
    idx = {c: int(c[1:]) - 1 for c in feats
           if c.startswith("V") and c[1:].isdigit()}
    if not idx:
        return {}
    d = sel.set_index("feature")
    raw = {}
    for c, b in idx.items():
        if c not in d.index:
            continue
        r = d.loc[c]
        if method == "fisher":
            v = -np.log10(max(float(r["pvalue"]), 1e-300))
        elif method == "auc":
            v = max(float(r["auc"]) - 0.5, 0.0)
        elif method in ("xgboost", "rf"):
            col = "gain_rank" if method == "xgboost" else "gini_rank"
            rk = r[col]
            v = 0.0 if pd.isna(rk) else 1.0 / float(rk)
        else:
            v = 1.0
        raw[b] = float(v)
    hi = max(raw.values()) if raw else 0.0
    return {b: (v / hi if hi > 0 else 1.0) for b, v in raw.items()}


def bits_to_indices(feats: list[str]) -> set[int]:
    """V1..V1024 column names -> zero-based Morgan bit indices."""
    return {int(c[1:]) - 1 for c in feats
            if c.startswith("V") and c[1:].isdigit()}


def add_rwse(g, walk_length: int = PE_DIM):
    """Random-walk structural encoding, matching run_transformers_*."""
    n = g.num_nodes
    if g.edge_index.numel() == 0:
        return torch.zeros(n, walk_length)
    A = torch.zeros(n, n)
    A[g.edge_index[0], g.edge_index[1]] = 1.0
    deg = A.sum(1, keepdim=True).clamp(min=1)
    P = A / deg
    out, Pk = [], torch.eye(n)
    for _ in range(walk_length):
        Pk = Pk @ P
        out.append(Pk.diagonal().clone())
    return torch.stack(out, dim=1)


def build_graphs(arm: Arm, model: str, feats: list[str], smiles: pd.Series,
                 verbose: bool = True, annot_bits: set[int] | None = None,
                 annot_score: dict | None = None):
    """Returns {Mapping.ID: Data}.

    `feats` go into `.extra` as a molecule-level block.  `annot_bits`, if
    given, are instead written into the ATOM features, widening x by
    ANNOT_DIM -- the graph-native version of their full-data selection.
    """
    tab = pd.read_csv(arm.data)
    missing = [c for c in feats if c not in tab.columns]
    if missing:
        raise SystemExit(f"selected features absent from {arm.data.name}: "
                         f"{missing[:5]}")
    X = tab[feats].to_numpy(dtype=np.float32) if feats else None
    ids = tab["Mapping.ID"].tolist()
    labels = tab["endpoint"].to_numpy(dtype=np.float32)

    graphs, bond_graphs, dropped = {}, {}, []
    for i, mid in enumerate(ids):
        smi = smiles.get(mid)
        if not isinstance(smi, str) or not smi:
            dropped.append(mid); continue
        g = mol_to_graph(smi, float(labels[i]))
        if g is None or g.num_nodes == 0:
            dropped.append(mid); continue
        if annot_bits is not None:
            from rdkit import Chem
            mol = Chem.MolFromSmiles(smi)
            g.x = torch.cat([g.x, annotate_selected_substructures(
                mol, annot_bits, annot_score)], dim=1)
        if X is not None:
            g.extra = torch.tensor(X[i]).view(1, -1)
        g.mid = mid
        if model == "mvgnn":
            bg = atom_graph_to_bond_graph(g)
            if bg is None or bg.num_nodes == 0:
                dropped.append(mid); continue
            if annot_bits is not None and bg.edge_attr.size(1) != g.x.size(1):
                # degenerate bond view (features.py falls back to a 27-wide
                # empty edge tensor); cannot batch against widened atoms
                dropped.append(mid); continue
            bond_graphs[mid] = bg
        elif model == "graphormer":
            spd, ep_ = precompute_structural_encodings(g)
            g.spd_flat, g.edgepath_flat = spd, ep_
        elif model == "gps_lap":
            g.pe = compute_laplacian_pe(g, k=PE_DIM)
        elif model == "gps_rwse":
            g.pe = add_rwse(g, PE_DIM)
        graphs[mid] = g
    if verbose and annot_bits is not None:
        xs = torch.cat([g.x[:, -ANNOT_DIM:] for g in graphs.values()])
        print(f"annot    : {len(annot_bits)} selected bits -> atom features; "
              f"{float((xs[:, 0] > 0).float().mean()) * 100:.1f}% of atoms are a "
              f"selected-substructure centre, "
              f"{float((xs[:, 3] > 0).float().mean()) * 100:.1f}% lie in one; "
              f"strength channel mean {float(xs[:, 2].mean()):.3f} "
              f"sd {float(xs[:, 2].std()):.3f}")
    if verbose:
        print(f"graphs   : {len(graphs)} built, {len(dropped)} dropped"
              f"{' (unparseable SMILES or empty bond view)' if dropped else ''}")
    return graphs, bond_graphs


# ----------------------------------------------------------------------------
# models
# ----------------------------------------------------------------------------

class ExtraEncoder(nn.Module):
    """Optional encoder for the selected-feature block.

    Off by default: the manuscript's models take `extra` straight into the
    prediction head, and that is the behaviour we keep.  With --extra-encoder
    the block is compressed first, which is closer to run_hybrid.py's
    fingerprint branch.  The wrapper lives here so no model file changes.
    """

    def __init__(self, model, n_in: int, n_out: int, dropout: float):
        super().__init__()
        self.model = model
        self.enc = nn.Sequential(nn.Linear(n_in, n_out), nn.ReLU(),
                                 nn.Dropout(dropout))

    def forward(self, *a, extra=None, **kw):
        return self.model(*a, extra=(None if extra is None
                                     else self.enc(extra.view(extra.size(0), -1))),
                          **kw)


def make_model(model: str, cfg: dict, extra_dim: int, device, in_dim: int = None):
    in_dim = ATOM_DIM if in_dim is None else in_dim
    common = dict(hidden=cfg["hidden"], dropout=cfg["dropout"])
    eff_extra = cfg["extra_encoder"] if (extra_dim and cfg["extra_encoder"]) else extra_dim
    if model in GNN_MODELS:
        m = MolGNN(in_dim=in_dim, n_layers=cfg["layers"],
                   conv_type=model.upper(), heads=cfg["heads"],
                   extra_dim=eff_extra, **common)
    elif model == "mvgnn":
        m = MVGNNCross(atom_dim=in_dim, atom_edge_dim=BOND_DIM,
                       bond_dim=BOND_DIM, bond_edge_dim=in_dim,
                       n_layers=cfg["layers"], extra_dim=eff_extra, **common)
    elif model == "graphormer":
        m = TrueGraphormer(in_dim=in_dim, num_heads=cfg["heads"],
                           num_layers=cfg["layers"], extra_dim=eff_extra, **common)
    elif model in ("gps_lap", "gps_rwse"):
        m = GraphGPSModel(in_dim=in_dim, pe_dim=PE_DIM, num_heads=cfg["heads"],
                          num_layers=cfg["layers"], extra_dim=eff_extra,
                          sign_flip=(model == "gps_lap"), **common)
    else:
        raise SystemExit(f"unknown model {model!r}")
    if extra_dim and cfg["extra_encoder"]:
        m = ExtraEncoder(m, extra_dim, cfg["extra_encoder"], cfg["dropout"])
    return m.to(device)


def forward_batch(model_name: str, model, batch, has_extra: bool):
    """Dispatch to each family's own forward signature."""
    extra = batch.extra if has_extra else None
    if model_name in GNN_MODELS:
        return model(batch.x, batch.edge_index, batch.batch, extra=extra)
    if model_name == "graphormer":
        return model(batch.x, batch.edge_index, batch.edge_attr, batch.batch,
                     batch.spd_flat, batch.edgepath_flat, extra=extra)
    if model_name in ("gps_lap", "gps_rwse"):
        return model(batch.x, batch.edge_index, batch.edge_attr, batch.batch,
                     batch.pe, extra=extra)
    raise SystemExit(f"forward_batch does not handle {model_name!r}")
