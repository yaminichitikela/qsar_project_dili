"""Build the four Assay+Structure feature matrices for the EHP 2026 arms."""
import sys
import pandas as pd

XLSX = ("/Users/yamini/Desktop/projects/qsar casepase/qsar_prediction/"
        "liver/expandedtox21data/hp6c00052_si_002.xlsx")
STRUCT = {"DILI": "data/structure_only_1063.csv",
          "DICT": "data/structure_only_dict.csv"}

s1 = pd.read_excel(XLSX, "Excel Table S1", header=2)
s2 = pd.read_excel(XLSX, "Excel Table S2", header=2)

assay_cols = [c for c in s1.columns if c.startswith("tox21.")]
cat = dict(zip(s2["Protocol name"], s2["Category"]))
missing = [c for c in assay_cols if c not in cat]
if missing:
    sys.exit(f"Table S2 does not categorise: {missing[:5]}")
# "Assay (new)" is the expanded panel (all 262 readouts); "Assay (old)" is
# the legacy panel alone (227).
groups = {"new": assay_cols,
          "old": [c for c in assay_cols if cat[c] == "Old"]}
print(f"assay readouts: {len(assay_cols)} total | "
      f"expanded(new) {len(groups['new'])} | legacy(old) {len(groups['old'])}")

s1 = s1.rename(columns={"Mapping ID": "Mapping.ID"})

for ep in ("DILI", "DICT"):
    st = pd.read_csv(STRUCT[ep])
    fp_cols = [c for c in st.columns if c.startswith("V")]
    st = st[["Mapping.ID"] + fp_cols + ["endpoint"]]
    print(f"\n{ep}: structure-only matrix {st.shape[0]} compounds, {len(fp_cols)} bits")

    for grp, cols in groups.items():
        a = s1[["Mapping.ID"] + cols].copy()
        # drop compounds with no readout at all; missingness is per compound, so
        # this reproduces the authors' arm sizes.
        a = a[a[cols].notna().all(axis=1)]
        m = st.merge(a, on="Mapping.ID", how="inner")
        assert m[cols].notna().all().all(), "unexpected per-assay missingness"
        m[cols] = m[cols].astype(int)

        out = m[["Mapping.ID"] + cols + fp_cols + ["endpoint"]]
        bal = out["endpoint"].value_counts().to_dict()
        path = f"data/assay_{grp}_structure_{ep.lower()}.csv"
        out.to_csv(path, index=False)
        print(f"  {grp:3s}+structure -> {out.shape[0]:4d} compounds, "
              f"{len(cols)} assays + {len(fp_cols)} bits = "
              f"{out.shape[1]-2} features | balance {bal} | {path}")
