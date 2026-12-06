"""Extract the four Assay+Structure arms of Excel Table S3 into the same schema
reproduce_published_cells.R already reads for structure-only.
"""
import pandas as pd

XLSX = ("/Users/yamini/Desktop/projects/qsar casepase/qsar_prediction/"
        "liver/expandedtox21data/hp6c00052_si_002.xlsx")
SEL = {"AUC-ROC": "auc", "Fisher's exact test": "fisher",
       "RF": "rf", "XGboost": "xgboost"}
MOD = {"NB": "nb", "SVM": "svm", "NNET": "nnet", "RF": "rf", "XGboost": "xgboost"}
ARM = {"Assay (new) + Structure": "new", "Assay (old) + Structure": "old"}

d = pd.read_excel(XLSX, "Excel Table S3", header=2)
d = d[d["Endpoint"].isin(ARM)].copy()
print("selection methods:", sorted(d["Feature selection method"].unique()))
print("algorithms       :", sorted(d["Machine learning algorithm"].unique()))


def split_pm(s):
    a, b = str(s).split("±")
    return float(a), float(b)


rows = []
for _, r in d.iterrows():
    auc, auc_sd = split_pm(r["AUC-ROC"])
    rows.append(dict(
        arm=ARM[r["Endpoint"]],
        endpoint=r["source"],
        sel_method=SEL[r["Feature selection method"]],
        cutoff=float(r["Cutoff"]),
        model=MOD[r["Machine learning algorithm"]],
        pub_nassay=int(r["Number of assays"]),
        pub_nstruct=int(r["Number of structures"]),
        pub_nfeat=int(r["Number of assays"]) + int(r["Number of structures"]),
        pub_auc=auc, pub_auc_sd=auc_sd,
        pub_ba=split_pm(r["BA"])[0], pub_mcc=split_pm(r["MCC"])[0]))

out = pd.DataFrame(rows).sort_values(
    ["arm", "endpoint", "sel_method", "cutoff", "model"])
out.to_csv("data/published_cells_assay.csv", index=False)
print(f"\nwrote data/published_cells_assay.csv  {len(out)} cells")
print(out.groupby(["arm", "endpoint"]).size().to_string())
# Table S4 names the best model per arm and is the authority on S3 ties.
#   DICT assay_new_only: AUC 0.69 twice -> S4 takes 20 assays + XGboost.
#   DILI structure:      AUC 0.73 twice -> S4 names the 80-bit XGboost cell,
#                        which an MCC tie-break would not pick, so that arm
#                        is pinned explicitly below.
TABLE_S4_PINNED = {("structure", "DILI"): ("xgboost", 80.0, "xgboost")}

print("\nbest published cell per arm:")
for (a, e), g in out.groupby(["arm", "endpoint"]):
    # AUC ties are broken on MCC, as Table S4 does.
    b = g.sort_values(["pub_auc", "pub_mcc"], ascending=False).iloc[0]
    if (a, e) in TABLE_S4_PINNED:
        sm, cut, mdl = TABLE_S4_PINNED[(a, e)]
        pin = g[(g.sel_method == sm) & (g.cutoff == cut)
                & (g.model == mdl)]
        if len(pin) != 1:
            raise SystemExit(f"pinned S4 cell for {a}/{e} not found")
        b = pin.iloc[0]
    print(f"  {a}+structure {e}: AUC {b.pub_auc:.2f} BA {b.pub_ba:.2f} "
          f"MCC {b.pub_mcc:.2f}  <- {b.sel_method} {b.cutoff:g} + {b.model} "
          f"({b.pub_nassay} assays + {b.pub_nstruct} bits)")
