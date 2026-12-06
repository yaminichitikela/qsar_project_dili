#!/usr/bin/env python3
"""Build the structure-only DILI arm of the EHP 2026 expanded-Tox21 benchmark."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
XLSX = (
    ROOT.parent.parent
    / "liver"
    / "expandedtox21data"
    / "hp6c00052_si_002.xlsx"
)
ENDPOINT = "DILI"   # overridden by --endpoint
OUT = None

NBITS = 1024
RADIUS = 2
DILI_CUTOFF = 0.4


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="DILI", choices=["DILI", "DICT"])
    a = ap.parse_args()
    global ENDPOINT, OUT
    ENDPOINT = a.endpoint
    OUT = ROOT / "data" / ("structure_only_1063.csv" if ENDPOINT == "DILI"
                           else "structure_only_dict.csv")
    if not XLSX.exists():
        sys.exit(f"SI workbook not found: {XLSX}")

    df = pd.read_excel(XLSX, "Excel Table S1", header=2)
    print(f"Table S1: {df.shape[0]} compounds x {df.shape[1]} columns")

    df = df[["Mapping ID", "Structure", f"{ENDPOINT}.score"]].copy()
    df = df.rename(columns={"Mapping ID": "Mapping.ID"})

    # --- labels -------------------------------------------------------------
    col = f"{ENDPOINT}.score"
    df[col] = pd.to_numeric(df[col], errors="coerce")
    n_all = len(df)
    df = df[df[col].notna()]
    print(f"with a DILI.score:      {len(df)}  (dropped {n_all - len(df)} unlabelled)")

    df["endpoint"] = (df[col] > DILI_CUTOFF).astype(int)
    print(f"label balance pre-RDKit: {(df.endpoint == 0).sum()} neg / "
          f"{(df.endpoint == 1).sum()} pos")

    # --- fingerprints -------------------------------------------------------
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=NBITS)

    rows, kept_idx, failed = [], [], []
    for idx, smi in df["Structure"].items():
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            failed.append((df.at[idx, "Mapping.ID"], smi))
            continue
        fp = gen.GetFingerprintAsNumPy(mol)
        rows.append(fp.astype(np.uint8))
        kept_idx.append(idx)

    print(f"RDKit-unparseable SMILES: {len(failed)}")
    for mid, smi in failed:
        print(f"    {mid}  {str(smi)[:70]}")

    X = pd.DataFrame(
        np.vstack(rows),
        columns=[f"V{i + 1}" for i in range(NBITS)],
        index=kept_idx,
    )
    out = pd.concat(
        [df.loc[kept_idx, ["Mapping.ID"]], X, df.loc[kept_idx, ["endpoint"]]],
        axis=1,
    )

    # --- sanity checks against Table S4 ------------------------------------
    n_neg = int((out.endpoint == 0).sum())
    n_pos = int((out.endpoint == 1).sum())
    print(f"\nfinal: {out.shape[0]} compounds x {NBITS} bits  "
          f"({n_neg} neg / {n_pos} pos)")
    print(f"duplicate Mapping.ID:  {out['Mapping.ID'].duplicated().sum()}")
    print(f"dead bits (all zero):  {int((X.sum(axis=0) == 0).sum())}")
    print(f"mean bits set per cpd: {X.sum(axis=1).mean():.1f}")

    expected = ((1063, 536, 527) if ENDPOINT == "DILI"
                else (591, 230, 361))   # Table S4 structure-only arms
    got = (out.shape[0], n_neg, n_pos)
    print(f"\nTable S4 expects n/neg/pos = {expected}")
    print(f"we got                      {got}  "
          f"{'MATCH' if got == expected else '*** MISMATCH ***'}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
