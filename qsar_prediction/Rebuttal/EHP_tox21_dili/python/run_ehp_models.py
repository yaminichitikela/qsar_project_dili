"""Run one (model, arm, endpoint) under the EHP authors' evaluation protocol.

WARNING: WITH --select-scope full OR ANY --protocol step, EVERY NUMBER HERE IS
INFLATED BY CONSTRUCTION. Report only as "under the authors' protocol".
Honest numbers come from run_hybrid.py / tune_graph_nested.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ehp_common import (ALL_MODELS, ANNOT_DIM, GNN_MODELS,  # noqa: E402
                          PROTOCOL_STEPS, bit_strengths, bits_to_indices,
                          build_graphs, forward_batch,
                          load_manuscript_config, make_model, sample_candidates,
                          make_paired_loader, mvgnn_loss, pick_features,
                          pool_columns, resolve_arm)

ROOT = HERE.parent
XLSX = ROOT.parent.parent / "liver" / "expandedtox21data" / "hp6c00052_si_002.xlsx"


def load_smiles() -> pd.Series:
    """Prefer the exported CSV so a cluster run needs no workbook."""
    csv = ROOT / "data" / "smiles.csv"
    if csv.exists():
        d = pd.read_csv(csv)
    else:
        d = pd.read_excel(XLSX, "Excel Table S1", header=2)[["Mapping ID", "Structure"]]
    # the exported CSV keeps the workbook's "Mapping ID"; the feature matrices
    # use R's "Mapping.ID" -- accept either
    d = d.rename(columns={"Mapping ID": "Mapping.ID"})
    if "Mapping.ID" not in d.columns or "Structure" not in d.columns:
        raise SystemExit(f"{csv} must have Mapping ID/Mapping.ID and Structure "
                         f"columns, found {list(d.columns)[:5]}")
    return d.set_index("Mapping.ID")["Structure"]


def youden(y, p):
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[int(np.argmax(tpr - fpr))])


def binary_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tp = int(((y == 1) & (pred == 1)).sum()); tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = 0.0 if den == 0 else (tp * tn - fp * fn) / den
    return dict(ba=(sens + spec) / 2, mcc=mcc, sensitivity=sens, specificity=spec)


def predict(model_name, model, graphs, bond_graphs, ids, has_extra, device, bs=256):
    model.eval()
    ps, ys = [], []
    with torch.no_grad():
        if model_name == "mvgnn":
            loader = make_paired_loader([graphs[m] for m in ids],
                                        [bond_graphs[m] for m in ids], bs, False)
            for ab, bb in loader:
                ab, bb = ab.to(device), bb.to(device)
                la, lb = model(ab, bb, extra=(ab.extra if has_extra else None))
                # the manuscript's own convention: mean of the two views
                ps.append((0.5 * (torch.sigmoid(la) + torch.sigmoid(lb))).cpu().numpy())
                ys.append(ab.y.cpu().numpy())
        else:
            for b in DataLoader([graphs[m] for m in ids], batch_size=bs):
                b = b.to(device)
                ps.append(torch.sigmoid(forward_batch(model_name, model, b,
                                                      has_extra)).cpu().numpy())
                ys.append(b.y.cpu().numpy())
    return np.concatenate(ps), np.concatenate(ys).astype(int)


def train_one(model_name, cfg, graphs, bond_graphs, tr_ids, stop_ids, extra_dim,
              device, seed, in_dim=None, fixed_budget=False):
    """fixed_budget=True trains for exactly cfg["max_epochs"] and returns the
    final model -- no checkpoint is selected, so nothing is held back and no
    held-out set influences the fit. This is what their NB/SVM/RF/NNET/XGBoost
    do: fit the whole training fold once, with no epochs to stop early."""
    epochs, patience = cfg["max_epochs"], cfg["patience"]
    torch.manual_seed(seed); np.random.seed(seed)
    has_extra = extra_dim > 0
    model = make_model(model_name, cfg, extra_dim, device, in_dim=in_dim)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                           weight_decay=cfg["weight_decay"])
    y_tr = np.array([float(graphs[m].y) for m in tr_ids])
    pw = torch.tensor(max((y_tr == 0).sum(), 1) / max((y_tr == 1).sum(), 1),
                      dtype=torch.float, device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)

    best, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        if model_name == "mvgnn":
            loader = make_paired_loader([graphs[m] for m in tr_ids],
                                        [bond_graphs[m] for m in tr_ids],
                                        cfg["batch_size"], True)
            for ab, bb in loader:
                ab, bb = ab.to(device), bb.to(device)
                opt.zero_grad()
                la, lb = model(ab, bb, extra=(ab.extra if has_extra else None))
                loss, _, _ = mvgnn_loss(la, lb, ab.y, pw, cfg["lam"])
                loss.backward(); opt.step()
        else:
            for b in DataLoader([graphs[m] for m in tr_ids],
                                batch_size=cfg["batch_size"], shuffle=True):
                b = b.to(device)
                opt.zero_grad()
                crit(forward_batch(model_name, model, b, has_extra), b.y).backward()
                opt.step()
        if fixed_budget:
            continue
        p, y = predict(model_name, model, graphs, bond_graphs, stop_ids,
                       has_extra, device)
        auc = roc_auc_score(y, p) if len(np.unique(y)) > 1 else 0.5
        if auc > best:
            best, bad = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if not fixed_budget and best_state is not None:
        model.load_state_dict(best_state)
    return model, best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=ALL_MODELS)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--endpoint", required=True, choices=["DILI", "DICT"])
    ap.add_argument("--select-scope", default="none",
                    choices=["none", "full", "fold"])
    # what the molecule-level `extra` block carries; "none" is a pure graph
    # model and the default, so a tabular branch is never added silently.
    ap.add_argument("--tabular", default=None,
                    choices=["none", "all", "selected", "annot"])
    ap.add_argument("--sel-method", default="none",
                    choices=["none", "fisher", "auc", "rf", "xgboost"])
    ap.add_argument("--cutoff", type=float, default=0.0)
    # explicit feature list from tools/build_published_features.py (Xu et al.
    # Table S5): their assay readouts verbatim, plus ECFP4 bits at their
    # reported counts chosen by their selector from our fingerprints, because
    # their V<n> bit indices are CDK/KNIME and not reproducible.
    ap.add_argument("--features-from", type=Path, default=None,
                    help="CSV with a 'feature' column: use exactly these "
                         "features as the tabular block")
    ap.add_argument("--protocol", dest="protocol", default="",
                    help="comma-separated steps of the authors' evaluation "
                         "protocol to reproduce: earlystop, threshold")
    ap.add_argument("--hidden", type=int, default=None)
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--heads", type=int, default=None)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--lam", type=float, default=None,
                    help="MVGNN disagreement weight")
    ap.add_argument("--config", default="auto", choices=["auto", "none"],
                    help="auto = the manuscript's winning config for this "
                         "family; explicit flags still override")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=None,
                    help="overrides the searched max_epochs")
    ap.add_argument("--patience", type=int, default=None,
                    help="overrides the searched patience")
    # inner = random search scored on a validation split carved from this
    # repeat's training fold; fixed = one config for every repeat.
    ap.add_argument("--no-early-stop", action="store_true")
    ap.add_argument("--hp-mode", default="once",
                    choices=["once", "inner", "fixed"])
    ap.add_argument("--hp-trials", type=int, default=8)
    ap.add_argument("--hp-folds", type=int, default=3,
                    help="--hp-mode once: how many repeats' training folds the "
                         "search averages over before fixing the winner")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--extra-encoder", type=int, default=0,
                    help="0 = feed selected features straight to the head, as "
                         "the manuscript's models do; >0 = compress first")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--results-root", type=Path, default=None,
                    help="parent for the auto-named run directory "
                         "(default results/rungE_incoming)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    protocol = {s for s in args.protocol.split(",") if s}
    if protocol - PROTOCOL_STEPS:
        raise SystemExit(f"unknown protocol step(s) "
                         f"{sorted(protocol - PROTOCOL_STEPS)}; "
                         f"choose from {sorted(PROTOCOL_STEPS)} "
                         f"(feature selection is --select-scope)")
    if args.select_scope != "none" and args.sel_method == "none":
        raise SystemExit("--select-scope requires --sel-method and --cutoff")
    if args.features_from is not None and args.select_scope != "full":
        raise SystemExit("--features-from fixes the full-data feature list, so "
                         f"it needs --select-scope full, not {args.select_scope!r}")
    if args.select_scope == "fold" and args.tabular == "annot":
        raise SystemExit(
            "--select-scope fold is not supported with --tabular annot: the "
            "selected substructures would differ per repeat, so the atom "
            "features would have to be rebuilt each time. Use --tabular "
            "selected for the honest-selection comparison.")

    arm = resolve_arm(args.arm, args.endpoint)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                          else ("cpu" if args.device == "auto" else args.device))

    tab = pd.read_csv(arm.data, nrows=1)
    pool = pool_columns(tab, arm.pool)
    if args.tabular is None:
        args.tabular = "selected" if args.select_scope != "none" else "none"
    if args.tabular == "selected" and args.select_scope == "none":
        raise SystemExit("--tabular selected requires --select-scope full|fold")
    annot_bits = annot_score = None
    fold_dir = None
    if args.select_scope == "fold":
        fold_dir = ROOT / "data" / "selection_fold" / f"{arm.endpoint}_{arm.name}"
        missing = [k for k in range(1, args.repeats + 1)
                   if not (fold_dir / f"fold_{k:02d}.csv").exists()]
        if missing:
            raise SystemExit(
                f"missing per-fold selection statistics in {fold_dir} "
                f"(folds {missing[:5]}{'...' if len(missing) > 5 else ''})\n"
                f"  generate with: Rscript R/export_selection_folds.R "
                f"{arm.data} {arm.pool} {arm.splits} {fold_dir}")
    if args.tabular == "none":
        feats = []
        sel_desc = "none -- pure graph model, no molecule-level features"
    elif args.tabular == "annot":
        if args.select_scope == "none":
            raise SystemExit("--tabular annot requires --select-scope full|fold")
        if not arm.selection.exists():
            raise SystemExit(f"missing selection statistics {arm.selection}")
        chosen = pick_features(pd.read_csv(arm.selection), args.sel_method,
                               args.cutoff, pool)
        _sel = pd.read_csv(arm.selection)
        annot_bits = bits_to_indices(chosen)
        annot_score = bit_strengths(_sel, args.sel_method, chosen)
        if not annot_bits:
            raise SystemExit(
                f"--tabular annot needs fingerprint bits, but arm "
                f"{arm.name!r} (pool {arm.pool!r}) selected none -- its pool "
                f"has no V-columns, so there are no substructures to draw on "
                f"the graph. Use --tabular selected for the assay-only arms.")
        # saturation makes the annotation near-constant, so warn rather than emit
        # an uninformative channel.
        if len(annot_bits) > 100:
            print(f"  WARNING: {len(annot_bits)} bits annotated; at this many "
                  f"the channel saturates and carries little signal")
        # assay columns are not substructures, so they cannot be drawn on the
        # graph; any that were selected still enter as a molecule-level block
        feats = [c for c in chosen if c.startswith("tox21.")]
        sel_desc = (f"{args.sel_method} {args.cutoff:g} ranked on ALL compounds "
                    f"-> {len(annot_bits)} bits drawn onto the ATOM features"
                    + (f" + {len(feats)} assay columns as a block" if feats else "")
                    + "  [full-data selection]")
    elif args.tabular == "all":
        feats = list(pool)
        sel_desc = f"all {len(pool)} pool features, no selection"
    elif args.select_scope == "fold":
        feats = []          # chosen per repeat, inside the loop
        sel_desc = (f"{args.sel_method} {args.cutoff:g} ranked INSIDE each "
                    f"training fold -> features differ per repeat  [honest]")
    elif args.select_scope == "full" and args.features_from is not None:
        if not args.features_from.exists():
            raise SystemExit(f"missing feature list {args.features_from}\n"
                             f"  generate with: python3 tools/build_published_features.py")
        want = [str(f).strip() for f in
                pd.read_csv(args.features_from)["feature"] if str(f).strip()]
        absent = [f for f in want if f not in set(pool)]
        if absent:
            raise SystemExit(f"{len(absent)} feature(s) from {args.features_from} "
                             f"are not in arm {arm.name!r}'s pool, e.g. {absent[:5]}")
        chosen = set(want)
        feats = [c for c in pool if c in chosen]      # pool order, reproducible
        n_assay = sum(1 for f in feats if f.startswith("tox21."))
        sel_desc = (f"fixed list {args.features_from.name}: {len(feats)} features "
                    f"({n_assay} assays from their Table S5 + "
                    f"{len(feats) - n_assay} bits at their count)  "
                    f"[fixed list]")
    elif args.select_scope == "full":
        if not arm.selection.exists():
            raise SystemExit(f"missing full-data selection statistics {arm.selection}\n"
                             f"  generate with: Rscript R/export_selection_pool.R "
                             f"{arm.data} {arm.pool} {arm.selection}")
        sel = pd.read_csv(arm.selection)
        feats = pick_features(sel, args.sel_method, args.cutoff, pool)
        sel_desc = (f"{args.sel_method} {args.cutoff:g} ranked on ALL compounds "
                    f"-> {len(feats)}/{len(pool)} features  "
                    f"[full-data selection]")
    else:
        raise SystemExit(f"cannot resolve features for --tabular {args.tabular} "
                         f"with --select-scope {args.select_scope}")

    proto_tag = "+".join(sorted(protocol)) if protocol else "none"
    sel_tag = {"none": "graphonly", "all": "alltab"}.get(
        args.tabular,
        ("annot-" if args.tabular == "annot" else "")
        + f"{args.select_scope}-{args.sel_method}{args.cutoff:g}")
    tag = args.tag or (f"{args.endpoint.lower()}_{arm.name}_{args.model}"
                       f"_{sel_tag}_protocol-{proto_tag}")
    root = args.results_root or (ROOT / "results" / "rungE_incoming")
    out = args.out or root / tag
    out.mkdir(parents=True, exist_ok=True)

    inflated = bool(protocol) or args.select_scope == "full"
    if inflated:
        print("!! INFLATED BY CONSTRUCTION -- label as 'under the authors' "
              "protocol' !!")
    print(f"tag      : {tag}")
    print(f"model    : {args.model}   arm: {arm.name} ({arm.pool})   "
          f"endpoint: {arm.endpoint}")
    print(f"data     : {arm.data.name}")
    print(f"splits   : {arm.splits.name}")
    print(f"features : {sel_desc}")
    print(f"protocol : {sorted(protocol) or ['none']}")
    print(f"device   : {device}   seeds: {args.seeds}")

    smiles = load_smiles()
    graphs, bond_graphs = build_graphs(arm, args.model, feats, smiles,
                                       annot_bits=annot_bits,
                                       annot_score=annot_score)
    extra_dim = len(feats)
    in_dim = next(iter(graphs.values())).x.shape[1]

    # under fold scope the columns change per repeat, so `extra` is re-attached
    # per repeat rather than baked into the graphs.
    pool_mat = pool_pos = None
    if fold_dir is not None:
        _t = pd.read_csv(arm.data)
        pool_mat = _t[pool].to_numpy(dtype=np.float32)
        pool_pos = {mid: i for i, mid in enumerate(_t["Mapping.ID"])}
        pool_col = {c: j for j, c in enumerate(pool)}

        def attach_fold(k: int) -> int:
            """Set .extra from fold k's own selection; returns its width."""
            sel_k = pd.read_csv(fold_dir / f"fold_{k:02d}.csv")
            chosen_k = pick_features(sel_k, args.sel_method, args.cutoff, pool)
            if len(chosen_k) < 2:
                raise SystemExit(f"fold {k}: selection kept {len(chosen_k)} "
                                 f"features; cannot train")
            cols = [pool_col[c] for c in chosen_k]
            for mid, g in graphs.items():
                g.extra = torch.tensor(
                    pool_mat[pool_pos[mid]][cols]).view(1, -1)
            return len(chosen_k)
    fixed_base = (load_manuscript_config(args.model) if args.config == "auto"
                  else dict(hidden=128, layers=3, heads=4, dropout=0.3, lr=1e-3,
                            weight_decay=0.0, lam=1.0,
                            _source="built-in defaults"))
    def finish(c: dict) -> dict:
        """Apply CLI overrides and the invariant fields to a candidate."""
        return dict(c,
                    batch_size=args.batch_size or c.get("batch_size", 64),
                    max_epochs=args.epochs or c.get("max_epochs", 300),
                    patience=args.patience or c.get("patience", 40),
                    extra_encoder=args.extra_encoder)

    if args.hp_mode == "fixed":
        cands = [finish(dict(fixed_base, batch_size=64, max_epochs=300,
                             patience=40))]
        print(f"config   : FIXED from {fixed_base['_source']}")
    else:
        cands = [finish(c) for c in sample_candidates(args.model, args.hp_trials)]
        how = ("one winner for all repeats, averaged over "
               f"{args.hp_folds} training folds" if args.hp_mode == "once"
               else "re-chosen independently for every repeat")
        print(f"config   : random search over this family's ranges, "
              f"{len(cands)} candidates, {how}; scored on validation splits "
              f"carved from training folds only (no test data)")

    # ---- --hp-mode once: one search up front, on training folds only ----
    chosen_once = None
    search_cache = out / "search.json"
    if args.hp_mode == "once" and len(cands) > 1 and search_cache.exists():
        # cached so a resumed or requeued job does not repeat the search, and
        # so the chosen configuration is auditable after the fact
        cj = json.loads(search_cache.read_text())
        if cj.get("candidates") == cands:
            chosen_once = int(cj["chosen"])
            print(f"reusing cached search: candidate {chosen_once} "
                  f"(mean inner val AUC {cj['scores'][chosen_once]:.3f})")
        else:
            print("cached search does not match this candidate list, redoing")
    if args.hp_mode == "once" and len(cands) > 1 and chosen_once is None:
        print(f"searching {len(cands)} candidates over the training folds of "
              f"repeats 1-{args.hp_folds} ...")
        scores = np.zeros(len(cands))
        for kk in range(1, args.hp_folds + 1):
            tid = set(pd.read_csv(arm.splits / f"repeat_{kk}" /
                                  f"repeat_{kk}-test_ids.csv")["Mapping.ID"])
            tr = [m for m in graphs if m not in tid]
            yy = [int(graphs[m].y) for m in tr]
            f_ids, v_ids = train_test_split(tr, test_size=0.2, stratify=yy,
                                            random_state=10_000 + kk)
            assert not (set(v_ids) & tid), "search split touched a test fold"
            ed = attach_fold(kk) if fold_dir is not None else extra_dim
            for ci, c in enumerate(cands):
                _, vauc = train_one(args.model, c, graphs, bond_graphs, f_ids,
                                    v_ids, ed, device,
                                    700_000 + 97 * ci + kk,
                                    in_dim=in_dim)
                scores[ci] += vauc / args.hp_folds
        chosen_once = int(np.argmax(scores))
        cf = cands[chosen_once]
        print(f"  winner: candidate {chosen_once}, mean inner val AUC "
              f"{scores[chosen_once]:.3f} | h={cf['hidden']} L={cf['layers']} "
              f"heads={cf['heads']} drop={cf['dropout']:.2f} "
              f"lr={cf['lr']:.1e} wd={cf['weight_decay']:.1e} "
              f"ep={cf['max_epochs']} pat={cf['patience']}")
        print("  ranking: " + ", ".join(f"{i}:{scores[i]:.3f}"
                                        for i in np.argsort(-scores)))
        search_cache.write_text(json.dumps(
            dict(chosen=chosen_once, scores=scores.tolist(),
                 hp_folds=args.hp_folds, candidates=cands), indent=2,
            default=str))

    rows = []
    for k in range(1, args.repeats + 1):
        f_out = out / f"repeat_{k:02d}_test.csv"
        if f_out.exists() and f_out.stat().st_size > 0:
            d = pd.read_csv(f_out)
            thr_col = d["thr"].iloc[0] if "thr" in d.columns else 0.5
            rows.append(dict(repeat=k, auc=roc_auc_score(d.y, d.p), thr=thr_col,
                             **binary_metrics(d.y.to_numpy(), d.p.to_numpy(), thr_col),
                             resumed=True))
            print(f"  repeat {k:2d}  already done, skipped")
            continue

        if fold_dir is not None:
            extra_dim = attach_fold(k)
            print(f"  repeat {k:2d}  fold-local selection kept {extra_dim} features")
        tid = set(pd.read_csv(arm.splits / f"repeat_{k}" /
                              f"repeat_{k}-test_ids.csv")["Mapping.ID"])
        te_ids = [m for m in graphs if m in tid]
        tr_all = [m for m in graphs if m not in tid]
        assert not (set(te_ids) & set(tr_all)), "train/test overlap"
        assert len(te_ids) > 0 and len(tr_all) > 0, f"empty fold in repeat {k}"
        y = [int(graphs[m].y) for m in tr_all]
        if args.no_early_stop:
            # same training data as their classifiers, and no held-out set of
            # any kind influencing the fit
            fit_ids, val, stop_ids = tr_all, [], []
        elif "earlystop" in protocol:
            # AUTHORS' PROTOCOL: the checkpoint is chosen on the test fold, so the
            # whole training fold is used, as their classifiers do.
            fit_ids, val, stop_ids = tr_all, [], te_ids
        else:
            fit_ids, val = train_test_split(tr_all, test_size=0.2, stratify=y,
                                            random_state=k)
            stop_ids = val

        # ---- choose the configuration using training-fold data only ----
        if len(cands) == 1 or chosen_once is not None:
            cfg = cands[chosen_once or 0]
            search = []
        else:
            # a different split from the early-stopping one, so the same
            # compounds do not both choose the config and stop the training
            sel_fit, sel_val = train_test_split(tr_all, test_size=0.2,
                                                stratify=y,
                                                random_state=10_000 + k)
            assert not (set(sel_val) & set(te_ids)), \
                "config search touched the test fold"
            search = []
            for ci, c in enumerate(cands):
                mdl, vauc = train_one(args.model, c, graphs, bond_graphs,
                                      sel_fit, sel_val, extra_dim, device,
                                      500_000 + 97 * ci + k,
                                      in_dim=in_dim)  # search always early-stops
                search.append((vauc, ci))
                del mdl
            search.sort(reverse=True)
            cfg = cands[search[0][1]]
            print(f"  repeat {k:2d}  picked candidate {search[0][1]} "
                  f"(inner val AUC {search[0][0]:.3f})  h={cfg['hidden']} "
                  f"L={cfg['layers']} drop={cfg['dropout']:.2f} "
                  f"lr={cfg['lr']:.1e} ep={cfg['max_epochs']}")

        pvs, pts = [], []
        for s_i in range(args.seeds):
            model, _ = train_one(args.model, cfg, graphs, bond_graphs, fit_ids,
                                 stop_ids, extra_dim, device, 1000 * s_i + k,
                                 in_dim=in_dim,
                                 fixed_budget=args.no_early_stop)
            if val:
                pv, yv = predict(args.model, model, graphs, bond_graphs, val,
                                 extra_dim > 0, device)
                pvs.append(pv)
            pt, yt = predict(args.model, model, graphs, bond_graphs, te_ids,
                             extra_dim > 0, device)
            pts.append(pt)
        pt = np.mean(pts, axis=0)
        pv = np.mean(pvs, axis=0) if pvs else None

        # AUTHORS' PROTOCOL: Youden's J read off the test fold, as their metric code does
        if "threshold" in protocol or pv is None:
            # AUTHORS' PROTOCOL (or the only option, when no fold was held back)
            thr = youden(yt, pt)
        else:
            thr = youden(yv, pv)
        m = binary_metrics(yt, pt, thr)
        pd.DataFrame({"Mapping.ID": te_ids, "y": yt, "p": pt,
                      "thr": thr}).to_csv(f_out, index=False)
        # validation probabilities are kept so a consensus formed later can
        # still set its threshold on held-out data rather than on the test fold
        if pv is not None:
            pd.DataFrame({"Mapping.ID": val, "y": yv, "p": pv}).to_csv(
                out / f"repeat_{k:02d}_val.csv", index=False)
        rows.append(dict(repeat=k, auc=roc_auc_score(yt, pt), thr=thr, **m,
                         chosen=(search[0][1] if search else 0),
                         hidden=cfg["hidden"], layers=cfg["layers"],
                         dropout=cfg["dropout"], lr=cfg["lr"],
                         max_epochs=cfg["max_epochs"], resumed=False))
        print(f"  repeat {k:2d}  AUC {rows[-1]['auc']:.3f}  BA {m['ba']:.3f}  "
              f"MCC {m['mcc']:.3f}  n_test {len(te_ids)}")

    lg = pd.DataFrame(rows)
    lg.to_csv(out / "per_repeat.csv", index=False)
    sd = lambda c: lg[c].std(ddof=1) if len(lg) > 1 else float("nan")
    (out / "meta.json").write_text(json.dumps(dict(
        tag=tag, model=args.model, arm=arm.name, endpoint=arm.endpoint,
        pool=arm.pool, n_pool=len(pool), n_features=len(feats),
        atom_dim=in_dim, annot_bits=(len(annot_bits) if annot_bits else 0),
        tabular=args.tabular, no_early_stop=args.no_early_stop,
        select_scope=args.select_scope, sel_method=args.sel_method,
        cutoff=args.cutoff, protocol=sorted(protocol), inflated=inflated,
        features_from=(str(args.features_from) if args.features_from else None),
        n_assay_features=sum(1 for f in feats if f.startswith("tox21.")),
        n_bit_features=sum(1 for f in feats if not f.startswith("tox21.")),
        hp_mode=args.hp_mode, hp_trials=len(cands),
        hp_source=("random search over family ranges, inner validation"
                   if len(cands) > 1 else fixed_base["_source"]),
        candidates=cands, seeds=args.seeds, repeats=args.repeats,
        auc_mean=float(lg.auc.mean()), auc_sd=float(sd("auc")),
        ba_mean=float(lg.ba.mean()), mcc_mean=float(lg.mcc.mean())),
        indent=2))
    print(f"\n{tag}: AUC {lg.auc.mean():.3f} +/- {sd('auc'):.3f} | "
          f"BA {lg.ba.mean():.3f} | MCC {lg.mcc.mean():.3f} "
          f"over {len(lg)} repeats")
    if inflated:
        print("!! reminder: inflated by construction !!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
