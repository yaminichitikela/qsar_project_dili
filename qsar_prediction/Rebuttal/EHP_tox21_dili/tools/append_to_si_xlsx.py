"""Append our rung E results to a COPY of the EHP supplementary workbook."""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import openpyxl
import pandas as pd
from openpyxl.styles import Font

ARM_LABEL = {"structure": "Structure only",
             "assay_new_structure": "Assay (new) + Structure",
             "assay_old_structure": "Assay (old) + Structure",
             "assay_new_only": "Assay only (new)",
             "assay_old_only": "Assay only (old)"}
ARM_ORDER = list(ARM_LABEL)
MODEL_LABEL = {"gcn": "GCN", "gat": "GAT", "gin": "GIN", "sage": "GraphSAGE",
               "mvgnn": "MVGNN", "graphormer": "Graphormer",
               "gps_lap": "GraphGPS (LapPE)", "gps_rwse": "GraphGPS (RWSE)",
               "consensus_8": "Consensus of 8"}
MODEL_ORDER = list(MODEL_LABEL)

BANNER_S3 = (
    "Rows below added by Chitikela et al. (rebuttal, {date}): graph neural "
    "network and graph transformer models trained on the authors' compounds "
    "under the authors' protocol -- their 20 stratified 70/30 splits "
    "(split_training_test.R, set.seed(k)), their feature selection computed "
    "on all compounds before splitting (Feature selection.R), the same "
    "selection cell as the authors' best-performing cell for each arm, and "
    "Youden's J read off the test fold. AUC-ROC is threshold-free; BA and MCC "
    "inherit the test-fold threshold and are therefore not independent "
    "estimates of performance. Mean +/- SD over 20 repeats. "
    "CAVEAT on the mixed Assay+Structure arms: the authors deposited the "
    "assay data (Table S1) but not the model-input matrix, so ours is a "
    "reconstruction. Applying their selector and cutoff to it yields the "
    "same number of features but systematically fewer assay features than "
    "their published split (e.g. DILI top-160: 56 assay + 104 structure "
    "here vs 71 + 89 published). The Structure-only and Assay-only arms are "
    "unaffected, their feature-pool composition being fixed by construction. "
    "Their Feature selection.R also calls set.seed() nowhere, while using "
    "colsample_bytree = 0.5, so the gain ranking is an unseeded draw; across "
    "8 seeds we observe 53-59 assay features where they report 71.")
BANNER_S12 = (
    "Rows below added by Chitikela et al. (rebuttal, {date}): same feature "
    "set as the rows above (DICT 23 assays + 37 structures = 60 features; "
    "DILI 71 + 89 = 160), selected by XGBoost gain on all compounds, under "
    "the authors' protocol. Mean +/- SD over the authors' 20 splits. "
    "CAVEAT: this is a mixed Assay+Structure arm. The assay matrix is "
    "reconstructed from Table S1 (the model-input matrix was not deposited), "
    "and our selected set holds the same number of features but fewer assay "
    "features than the published split (DICT 18+42 vs 23+37; DILI 56+104 vs "
    "71+89). Comparisons on this arm are therefore same-protocol but not "
    "same-features.")


def pm(m, s):
    return f"{m:.2f}±{s:.2f}" if pd.notna(s) else f"{m:.2f}"


def counts(sel_dir: Path, ep: str, arm: str, cutoff: int):
    """How many of OUR top-N selected features are assay vs structure."""
    f = sel_dir / f"selection_{ep.upper()}_{arm}.csv"
    if not f.exists():
        return None, None
    d = pd.read_csv(f).dropna(subset=["gain_rank"])
    top = d.nsmallest(int(cutoff), "gain_rank")
    n_assay = int(top.feature.str.startswith("tox21").sum())
    return n_assay, int(len(top) - n_assay)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", type=Path, required=True)
    ap.add_argument("--metrics", type=Path,
                    default=Path("results/rungE_paper/metrics_full_rungE.csv"))
    ap.add_argument("--cells", type=Path, default=Path("data/published_best_cell.csv"))
    ap.add_argument("--sel-dir", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--date", default="2026-11-29")
    args = ap.parse_args()

    out = args.out or args.xlsx.with_name(
        args.xlsx.stem + "_with_rebuttal_rows.xlsx")
    shutil.copy2(args.xlsx, out)
    print(f"[1] copied original -> {out}")
    print("    (the authors' file is left untouched)")

    m = pd.read_csv(args.metrics)
    m["ep"] = m.endpoint.str.lower()
    cells = pd.read_csv(args.cells)
    wb = openpyxl.load_workbook(out)

    # ---------------- Excel Table S3 ----------------
    ws = wb["Excel Table S3"]
    start = ws.max_row + 2
    ws.cell(row=start, column=1,
            value=BANNER_S3.format(date=args.date)).font = Font(bold=True)
    r = start + 1
    n3 = 0
    for ep in ("DILI", "DICT"):
        for arm in ARM_ORDER:
            c = cells[(cells.arm == arm) & (cells.endpoint == ep)]
            if c.empty:
                continue
            c = c.iloc[0]
            na, ns = counts(args.sel_dir, ep, arm, c.cutoff)
            g = m[(m.ep == ep.lower()) & (m.arm == arm)]
            for mdl in MODEL_ORDER:
                h = g[g.model == mdl]
                if h.empty:
                    continue
                h = h.iloc[0]
                ws.cell(row=r, column=1, value="XGboost")          # selector
                ws.cell(row=r, column=2, value=int(c.cutoff))      # cutoff
                ws.cell(row=r, column=3, value=ep)                 # source
                ws.cell(row=r, column=4, value=f"{MODEL_LABEL[mdl]} (this work)")
                ws.cell(row=r, column=5, value=pm(h["ROC-AUC"], h["ROC-AUC_sd"]))
                ws.cell(row=r, column=6,
                        value=pm(h["Bal-Acc"] / 100, h["Bal-Acc_sd"] / 100))
                ws.cell(row=r, column=7, value=pm(h["MCC"], h["MCC_sd"]))
                ws.cell(row=r, column=8, value=na)
                ws.cell(row=r, column=9, value=ns)
                ws.cell(row=r, column=10, value=ARM_LABEL[arm])
                r += 1
                n3 += 1
    print(f"[2] Excel Table S3   : appended {n3} rows starting at row {start+1}")

    # ---------------- Excel Table S12 ----------------
    ws = wb["Excel Table S12"]
    start = ws.max_row + 2
    ws.cell(row=start, column=1,
            value=BANNER_S12.format(date=args.date)).font = Font(bold=True)
    r = start + 1
    n12 = 0
    for ep in ("DICT", "DILI"):
        arm = "assay_new_structure"
        c = cells[(cells.arm == arm) & (cells.endpoint == ep)].iloc[0]
        na, ns = counts(args.sel_dir, ep, arm, c.cutoff)
        g = m[(m.ep == ep.lower()) & (m.arm == arm)]
        for mdl in MODEL_ORDER:
            h = g[g.model == mdl]
            if h.empty:
                continue
            h = h.iloc[0]
            ws.cell(row=r, column=1, value=f"{MODEL_LABEL[mdl]} (this work)")
            ws.cell(row=r, column=2, value=ep)
            ws.cell(row=r, column=3,
                    value=pm(h["Bal-Acc"] / 100, h["Bal-Acc_sd"] / 100))
            ws.cell(row=r, column=4, value=pm(h["MCC"], h["MCC_sd"]))
            ws.cell(row=r, column=5, value=pm(h["ROC-AUC"], h["ROC-AUC_sd"]))
            ws.cell(row=r, column=6, value="Assay (new) + Structure")
            ws.cell(row=r, column=7, value=na)
            ws.cell(row=r, column=8, value=ns)
            r += 1
            n12 += 1
    print(f"[3] Excel Table S12  : appended {n12} rows starting at row {start+1}")

    wb.save(out)
    print(f"[4] saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
