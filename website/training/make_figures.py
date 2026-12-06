"""
Grayscale ROC / PR figure for the website, drawn from the test-set
probabilities saved by qsar_prediction/mito/qsar_mito.ipynb.

Run from the website/ folder:
    python training/make_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

ROOT = Path(__file__).resolve().parents[1]
MITO = ROOT.parent / "qsar_prediction" / "mito"
OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)

base = np.load(MITO / "mito_base_probs_test.npy", allow_pickle=True).item()
y = np.load(MITO / "mito_y_test.npy")
classical = ["Random Forest", "SVM", "XGBoost"]
gnn = ["GCN", "GAT", "GIN", "SAGE"]

# Identity is carried by line style as well as gray level, so the figure
# reads in print and without color.
series = [
    ("Consensus (all 7)", np.mean([base[m] for m in classical + gnn], axis=0),
     dict(color="#111111", lw=2.2, ls="-")),
    ("Consensus-Classical", np.mean([base[m] for m in classical], axis=0),
     dict(color="#555555", lw=1.8, ls="--")),
    ("Consensus-GNN", np.mean([base[m] for m in gnn], axis=0),
     dict(color="#8a8a8a", lw=1.8, ls=":")),
]

plt.rcParams.update({"font.family": "serif", "font.size": 10,
                     "axes.edgecolor": "#888888", "axes.linewidth": 0.8,
                     "xtick.color": "#444444", "ytick.color": "#444444"})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))

for name, p, style in series:
    fpr, tpr, _ = roc_curve(y, p)
    ax1.plot(fpr, tpr, label=f"{name}  AUC {roc_auc_score(y, p):.3f}", **style)
    pre, rec, _ = precision_recall_curve(y, p)
    ax2.plot(rec, pre, label=f"{name}  AP {average_precision_score(y, p):.3f}", **style)

ax1.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls="-")
ax1.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
ax2.axhline(y.mean(), color="#bbbbbb", lw=1)
ax2.text(0.02, y.mean() + 0.015, f"prevalence {y.mean():.2f}", color="#777777", fontsize=8)
ax2.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve", ylim=(0, 1.02))

for ax in (ax1, ax2):
    ax.grid(color="#eeeeee", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right" if ax is ax1 else "lower left")

fig.suptitle(f"Held-out test set (n = {len(y)}, {int(y.sum())} active)",
             fontsize=10, color="#444444")
fig.tight_layout()
fig.savefig(OUT / "roc_pr.png", dpi=180, facecolor="white")
print(f"Saved {OUT / 'roc_pr.png'}")
