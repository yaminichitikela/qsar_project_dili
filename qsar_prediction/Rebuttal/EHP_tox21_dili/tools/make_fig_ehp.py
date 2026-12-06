"""Figure in the style of Figure 2A/3A of Xu et al., with the published
baseline.
"""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

ARMS = ["Assay only (old)", "Assay only (new)", "Structure only",
        "Assay (old) + Structure", "Assay (new) + Structure"]
ARMKEY = {"Assay only (old)": "assay_old_only", "Assay only (new)": "assay_new_only",
          "Structure only": "structure", "Assay (old) + Structure": "assay_old_structure",
          "Assay (new) + Structure": "assay_new_structure"}
METRICS = [("ROC-AUC", "AUC-ROC", "auc"), ("Bal-Acc", "BA", "ba"), ("MCC", "MCC", "mcc")]
GREY = ["#D9D9D9", "#808080", "#1A1A1A"]
EDGE = "#333333"
# matplotlib draws the hatch in the EDGE colour, so a dark hatch on the
# near-black MCC bar is invisible: hatch those in white instead.
HATCH_EDGE = ["#333333", "#333333", "#FFFFFF"]

pub = json.loads(Path("results/rungE_paper/pub_best_cells.json").read_text())
m = pd.read_csv("results/rungE_paper/metrics_full_rungE.csv")
m["ep"] = m.endpoint.str.upper()


def split(s):
    a, b = str(s).split("±")
    return float(a), float(b)


def ours(ep, arm, key):
    r = m[(m.ep == ep) & (m.arm == ARMKEY[arm]) & (m.model == "consensus_7")].iloc[0]
    v, s = r[key], r[key + "_sd"]
    if key == "Bal-Acc":
        v, s = v / 100, s / 100
    return float(v), float(s)


def composition(ep, arm):
    cut = pub[f"{ep}|{arm}"]["cut"]
    d = pd.read_csv(f"data/selection_{ep}_{ARMKEY[arm]}.csv").dropna(subset=["gain_rank"])
    top = d.nsmallest(int(cut), "gain_rank")
    na = int(top.feature.str.startswith("tox21").sum())
    ns = int(len(top) - na)
    if ns == 0:
        return f"{na} assays"
    if na == 0:
        return f"{ns} structures"
    return f"{na} assays +\n{ns} structures"


def draw(ep: str, out: Path, panel: str | None = None):
    fig, ax = plt.subplots(figsize=(13.4, 6.4))
    x = np.arange(len(ARMS))
    w = 0.105          # bar width
    pair = 0.058       # half-gap between the baseline/consensus pair
    group = 0.30       # gap between the three metric groups
    for mi, (key, lab, pk) in enumerate(METRICS):
        pv, ps, ov, os_ = [], [], [], []
        for arm in ARMS:
            a, b = split(pub[f"{ep}|{arm}"][pk])
            pv.append(a); ps.append(b)
            a, b = ours(ep, arm, key)
            ov.append(a); os_.append(b)
        off = (mi - 1) * group
        xb = x + off - pair
        xo = x + off + pair
        ax.bar(xb, pv, w, yerr=ps, capsize=2.6, color=GREY[mi],
               edgecolor=HATCH_EDGE[mi], linewidth=0.9, hatch="////",
               error_kw=dict(elinewidth=1.0, capthick=1.0, ecolor=EDGE))
        # a thin dark outline so the white-hatched bar still has a border
        ax.bar(xb, pv, w, color="none", edgecolor=EDGE, linewidth=0.9)
        ax.bar(xo, ov, w, yerr=os_, capsize=2.6, color=GREY[mi], edgecolor=EDGE,
               linewidth=0.9, error_kw=dict(elinewidth=1.0, capthick=1.0, ecolor=EDGE))
        # value above each bar, rotated, so adjacent bars stay readable
        for xx, vv, ss in list(zip(xb, pv, ps)) + list(zip(xo, ov, os_)):
            ax.text(xx, vv + ss + 0.022, f"{vv:.2f}", ha="center", va="bottom",
                    rotation=90, fontsize=8.6, color="#1A1A1A")
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.50, 0.75, 1.00])
    ax.set_ylabel("Value", fontsize=13)
    ax.set_xlim(-0.62, len(ARMS) - 0.38)
    ax.set_xticks(x); ax.set_xticklabels([])
    ax.tick_params(axis="y", labelsize=12)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.8); ax.spines[sp].set_color("#666666")
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#E6E6E6", linewidth=0.7)
    if panel:
        ax.text(-0.085, 1.04, panel, transform=ax.transAxes,
                fontsize=16, fontweight="bold", va="bottom", ha="left")
    h = [Patch(facecolor=GREY[i], edgecolor=EDGE, lw=0.9, label=l)
         for i, (_, l, _) in enumerate(METRICS)]
    h += [Patch(facecolor="white", edgecolor=EDGE, lw=0.9, hatch="////",
                label="Xu et al. (baseline)"),
          Patch(facecolor="white", edgecolor=EDGE, lw=0.9, label="Graph consensus")]
    ax.legend(handles=h, ncol=5, fontsize=11, frameon=False,
              loc="lower center", bbox_to_anchor=(0.5, 1.015),
              handlelength=1.6, columnspacing=1.5)

    rows = [("Feature", list(ARMS)),
            ("Baseline model", [pub[f"{ep}|{a}"]["model"] for a in ARMS]),
            ("Feature Selection", [pub[f"{ep}|{a}"]["sel"] for a in ARMS]),
            ("Feature Composition", [composition(ep, a) for a in ARMS])]
    for ri, (lab, vals) in enumerate(rows):
        y = -0.135 - ri * 0.115
        ax.text(-0.085, y, lab, transform=ax.transAxes, ha="right", va="center",
                fontsize=11, color="#333333")
        for xi, v in enumerate(vals):
            ax.text((xi + 0.6) / len(ARMS) * 0.955 - 0.015, y, v,
                    transform=ax.transAxes, ha="center", va="center",
                    fontsize=10.5, color="#1A1A1A")
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out} and {out.with_suffix('.pdf')}")


R = Path("results/rungE_paper")
draw("DILI", R / "fig_ehp_dili.png")
draw("DICT", R / "fig_ehp_dict.png")
