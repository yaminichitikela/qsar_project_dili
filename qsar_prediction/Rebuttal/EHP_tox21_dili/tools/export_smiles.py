#!/usr/bin/env python3
"""Export Excel Table S1's Mapping ID / Structure pair to data/smiles.csv."""
from pathlib import Path
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
XLSX = ROOT.parent.parent / "liver" / "expandedtox21data" / "hp6c00052_si_002.xlsx"
OUT = ROOT / "data" / "smiles.csv"

df = pd.read_excel(XLSX, "Excel Table S1", header=2)[["Mapping ID", "Structure"]]
df.to_csv(OUT, index=False)
h = hashlib.sha256(OUT.read_bytes()).hexdigest()[:16]
print(f"{len(df)} rows -> {OUT}")
print(f"missing SMILES: {df['Structure'].isna().sum()}")
print(f"sha256[:16] = {h}")
