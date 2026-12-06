"""Standalone two-sheet workbook: Table S3 and Table S12, theirs + ours."""
from __future__ import annotations

import argparse
from pathlib import Path

import openpyxl
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

YELLOW = PatternFill("solid", fgColor="FFFF00")
BOLD = Font(bold=True)

ARM_LABEL = {"structure": "Structure only",
             "assay_new_structure": "Assay (new) + Structure",
             "assay_old_structure": "Assay (old) + Structure",
             "assay_new_only": "Assay only (new)",
             "assay_old_only": "Assay only (old)"}
ARM_ORDER = list(ARM_LABEL)
# GraphGPS uses LapPE, as the earlier assay models did; the RWSE variant is
# the same architecture and is left out so no architecture is counted twice.
MODEL_LABEL = {"gcn": "GCN", "gat": "GAT", "gin": "GIN", "sage": "GraphSAGE",
               "mvgnn": "MVGNN", "graphormer": "Graphormer",
               "gps_lap": "GraphGPS", "consensus_7": "Consensus of 7"}
MODEL_ORDER = list(MODEL_LABEL)
CONSENSUS = "consensus_7"

NOTE = ("Rows highlighted below are ours (Chitikela et al.). Graph neural network "
        "and graph transformer models trained on the authors' compounds under the "
        "authors' evaluation protocol: their 20 stratified 70/30 splits, feature "
        "selection computed on the full dataset using the same selection cell as "
        "the authors' best-performing cell for each arm, and the test-fold Youden "
        "threshold used by their metric code. Mean +/- SD over 20 repeats. These "
        "are protocol-matched figures for comparison with the published values, "
        "not held-out performance estimates. AUC-ROC is threshold-free; BA and MCC "
        "depend on the threshold rule above. Assay/structure counts are our own "
        "selected sets; the assay matrix is reconstructed from Table S1, which the "
        "authors did not deposit in model-input form.")


def pm(m, s):
    return f"{m:.2f}±{s:.2f}" if pd.notna(s) else f"{m:.2f}"


def counts(sel_dir: Path, ep: str, arm: str, cutoff: int):
    f = sel_dir / f"selection_{ep.upper()}_{arm}.csv"
    if not f.exists():
        return None, None
    d = pd.read_csv(f).dropna(subset=["gain_rank"])
    top = d.nsmallest(int(cutoff), "gain_rank")
    na = int(top.feature.str.startswith("tox21").sum())
    return na, int(len(top) - na)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--si", type=Path, required=True)
    ap.add_argument("--metrics", type=Path,
                    default=Path("results/rungE_paper/metrics_full_rungE.csv"))
    ap.add_argument("--cells", type=Path, default=Path("data/published_best_cell.csv"))
    ap.add_argument("--sel-dir", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path,
                    default=Path("results/rungE_paper/EHP_comparison_S3_S12.xlsx"))
    args = ap.parse_args()

    src = openpyxl.load_workbook(args.si, read_only=True)
    m = pd.read_csv(args.metrics)
    m["ep"] = m.endpoint.str.upper()
    cells = pd.read_csv(args.cells)

    out = openpyxl.Workbook()
    out.remove(out.active)

    # ---------------- Table S3 ----------------
    ws = out.create_sheet("Table S3")
    srows = [r for r in src["Excel Table S3"].iter_rows(values_only=True)]
    for r in srows:
        ws.append(list(r))
    ws.cell(row=1, column=1).font = BOLD
    for c in range(1, 11):
        ws.cell(row=3, column=c).font = BOLD
    n_their = ws.max_row

    ws.append([])
    note_row = ws.max_row + 1
    ws.cell(row=note_row, column=1, value=NOTE).font = BOLD
    ws.cell(row=note_row, column=1).alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[note_row].height = 90

    r = note_row + 1
    n_ours = 0
    for ep in ("DILI", "DICT"):
        for arm in ARM_ORDER:
            c = cells[(cells.arm == arm) & (cells.endpoint == ep)]
            if c.empty:
                continue
            c = c.iloc[0]
            na, ns = counts(args.sel_dir, ep, arm, c.cutoff)
            g = m[(m.ep == ep) & (m.arm == arm)]
            for mdl in MODEL_ORDER:
                h = g[g.model == mdl]
                if h.empty:
                    continue
                h = h.iloc[0]
                vals = ["XGboost", int(c.cutoff), ep,
                        f"{MODEL_LABEL[mdl]} (this work)",
                        pm(h["ROC-AUC"], h["ROC-AUC_sd"]),
                        pm(h["Bal-Acc"] / 100, h["Bal-Acc_sd"] / 100),
                        pm(h["MCC"], h["MCC_sd"]), na, ns, ARM_LABEL[arm]]
                for ci, v in enumerate(vals, 1):
                    cell = ws.cell(row=r, column=ci, value=v)
                    # highlight only the consensus row, the pre-specified reporting unit.
                    if mdl == CONSENSUS:
                        cell.fill = YELLOW
                        cell.font = BOLD
                r += 1
                n_ours += 1
    for col, w in zip("ABCDEFGHIJ", (22, 8, 9, 26, 13, 13, 13, 18, 20, 24)):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A4"
    print(f"[Table S3 ] {n_their} published rows + {n_ours} ours (highlighted)")

    # ---------------- Table S12 ----------------
    ws = out.create_sheet("Table S12")
    srows = [r for r in src["Excel Table S12"].iter_rows(values_only=True)]
    for r_ in srows:
        ws.append(list(r_))
    ws.cell(row=1, column=1).font = BOLD
    for c in range(1, 9):
        ws.cell(row=3, column=c).font = BOLD
    n_their = ws.max_row

    ws.append([])
    note_row = ws.max_row + 1
    ws.cell(row=note_row, column=1,
            value=NOTE + " Note that Table S12 covers only the Assay (new) + "
                         "Structure arm, and tunes NNET, RF and SVM only: e1071 "
                         "provides no tuning wrapper for XGBoost or NB, which hold "
                         "the best cell in 8 of the 10 arms of Table S3.").font = BOLD
    ws.cell(row=note_row, column=1).alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[note_row].height = 105

    r = note_row + 1
    n_ours = 0
    for ep in ("DICT", "DILI"):
        arm = "assay_new_structure"
        c = cells[(cells.arm == arm) & (cells.endpoint == ep)].iloc[0]
        na, ns = counts(args.sel_dir, ep, arm, c.cutoff)
        g = m[(m.ep == ep) & (m.arm == arm)]
        for mdl in MODEL_ORDER:
            h = g[g.model == mdl]
            if h.empty:
                continue
            h = h.iloc[0]
            vals = [f"{MODEL_LABEL[mdl]} (this work)", ep,
                    pm(h["Bal-Acc"] / 100, h["Bal-Acc_sd"] / 100),
                    pm(h["MCC"], h["MCC_sd"]),
                    pm(h["ROC-AUC"], h["ROC-AUC_sd"]),
                    "Assay (new) + Structure", na, ns]
            for ci, v in enumerate(vals, 1):
                cell = ws.cell(row=r, column=ci, value=v)
                if mdl == CONSENSUS:
                    cell.fill = YELLOW
                    cell.font = BOLD
            r += 1
            n_ours += 1
    for col, w in zip("ABCDEFGH", (28, 10, 13, 13, 13, 26, 18, 20)):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A4"
    print(f"[Table S12] {n_their} published rows + {n_ours} ours (highlighted)")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.save(args.out)
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
