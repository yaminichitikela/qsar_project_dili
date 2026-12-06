"""Appendix table for the EHP comparison: per-model results, both endpoints."""
from __future__ import annotations
import pandas as pd
from pathlib import Path

ARMS = [("structure", "Structure only"),
        ("assay_new_structure", "Assay (new) + Structure"),
        ("assay_old_structure", "Assay (old) + Structure"),
        ("assay_new_only", "Assay only (new)"),
        ("assay_old_only", "Assay only (old)")]
MODELS = [("gcn","GCN"),("gat","GAT"),("gin","GIN"),("sage","GraphSAGE"),
          ("mvgnn","MV-GNN$^{\\text{cross}}$"),("graphormer","Graphormer"),
          ("gps_lap","GraphGPS")]
R = Path("results/rungE_paper")
m = pd.read_csv(R / "metrics_full_rungE.csv"); m["ep"] = m.endpoint.str.upper()

def cell(ep, arm, model):
    g = m[(m.ep == ep) & (m.arm == arm) & (m.model == model)]
    if g.empty: return None
    r = g.iloc[0]
    # AUC-ROC, BA and MCC only: these are the three metrics Xu et al. report,
    # so every column here has a published counterpart.
    return (f"{r['ROC-AUC']:.2f} $\\pm$ {r['ROC-AUC_sd']:.2f}",
            f"{r['Bal-Acc']/100:.2f} $\\pm$ {r['Bal-Acc_sd']/100:.2f}",
            f"{r['MCC']:.2f} $\\pm$ {r['MCC_sd']:.2f}")

out = [r"""\begin{table*}[t]
\centering
\caption{Per-model results on the expanded Tox21 DILI and DICT data sets of
Xu~\textit{et al.}~\cite{xu2026expanded}, under their evaluation protocol.
Values are mean $\pm$ standard deviation over their 20 stratified 70/30
splits, to two decimal places. The consensus averages the predicted
probabilities of the seven graph models.}
\label{tab:ehp_comparison_full}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llcccccc}
\toprule
 & & \multicolumn{3}{c}{\textbf{DILI}} & \multicolumn{3}{c}{\textbf{DICT}} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
\textbf{Feature set} & \textbf{Model} & \textbf{AUC-ROC} & \textbf{BA} & \textbf{MCC}
 & \textbf{AUC-ROC} & \textbf{BA} & \textbf{MCC} \\
\midrule"""]
for i, (arm, lab) in enumerate(ARMS):
    if i: out.append(r"\midrule")
    for j, (mk, mlab) in enumerate(MODELS + [("consensus_7", r"\textbf{Consensus}")]):
        c = []
        for ep in ("DILI", "DICT"):
            v = cell(ep, arm, mk)
            c += list(v) if v else ["--"] * 3
        first = f"\\multirow{{{len(MODELS)+1}}}{{*}}{{{lab}}}" if j == 0 else ""
        out.append(f"{first} & {mlab} & " + " & ".join(c) + r" \\")
out.append(r"""\bottomrule
\end{tabular}}
\end{table*}""")
(R / "generated").mkdir(exist_ok=True)
(R / "generated" / "ehp_table_appendix.tex").write_text("\n".join(out))
print("wrote", R / "generated" / "ehp_table_appendix.tex")
print()
print("Consensus rows (what the text quotes):")
for arm, lab in ARMS:
    d = cell("DILI", arm, "consensus_7"); t = cell("DICT", arm, "consensus_7")
    print(f"  {lab:24s} DILI {d[0]:18s} DICT {t[0]}")
