"""Split the combined top-10 figure into two, per reviewer comment 14.

The published Figure 10 packs ten molecular structures and a Tanimoto
similarity heatmap into one mosaic, with the heatmap occupying the bottom-right
two slots and carrying no panel label. The reviewer asked for the heatmap to be
a separate panel with its own label. This writes them as two independent
figures, so each gets its own number and caption:

    top10_structures_only.png   ten structures, panels (a)-(j)
    top10_tanimoto_heatmap.png  similarity matrix, on its own

Everything else is transcribed unchanged from
top10_broadly_active_common_core.ipynb: the same compounds, the same MCS
highlighting for Pair A and Pair B, the same Morgan(2, 2048) fingerprints, the
same colour map and scale. Only the layout changes.

Usage: python split_top10_figure.py
"""
import io
import os
import string
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdFMCS
from rdkit.Chem.Draw import rdMolDraw2D

warnings.filterwarnings('ignore')
RDLogger.DisableLog('rdApp.*')

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.abspath(os.path.join(HERE, '..', '..'))
OUT = os.path.join(BASE, 'results')

TOP10_CIDS = [11057, 5288209, 2724411, 62770, 457193,
              108005, 443939, 2723598, 19042, 5284469]
PAIRS = {2724411: (11057, '#AED6F1'), 11057: (2724411, '#AED6F1'),
         62770: (443939, '#A9DFBF'), 443939: (62770, '#A9DFBF')}
MOL_SIZE = (900, 720)   # high-resolution canvas so atom labels stay crisp
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def load():
    smi = pd.concat([
        pd.read_csv(f'{BASE}/cleaned_datasets/combined_hepg2_casepase.csv',
                    usecols=['PUBCHEM_CID', 'PUBCHEM_EXT_DATASOURCE_SMILES']),
        pd.read_csv(f'{BASE}/cleaned_datasets/AID_1346980_cleaned.csv',
                    usecols=['PUBCHEM_CID', 'PUBCHEM_EXT_DATASOURCE_SMILES']),
    ]).dropna(subset=['PUBCHEM_EXT_DATASOURCE_SMILES']).drop_duplicates('PUBCHEM_CID')

    adf = pd.read_csv(f'{BASE}/results/all_cell_line_comparisions/'
                      'consistent_compounds_caspase_all.csv')
    assay_cols = [c for c in adf.columns if c not in ('PUBCHEM_CID', 'pattern', 'behavior')]
    adf['n_active'] = (adf[assay_cols] == 'Active').sum(axis=1)

    df = adf[adf.PUBCHEM_CID.isin(TOP10_CIDS)].merge(smi, on='PUBCHEM_CID', how='left')
    df['mol'] = df.PUBCHEM_EXT_DATASOURCE_SMILES.apply(
        lambda s: Chem.MolFromSmiles(s) if pd.notna(s) else None)
    df = df[df.mol.notna()].reset_index(drop=True)
    df['fp'] = df.mol.apply(gen.GetFingerprint)
    return df


def mcs_mol(df, a, b):
    ma = df[df.PUBCHEM_CID == a]['mol'].values[0]
    mb = df[df.PUBCHEM_CID == b]['mol'].values[0]
    res = rdFMCS.FindMCS([ma, mb], timeout=30,
                         ringMatchesRingOnly=True, completeRingsOnly=True)
    return Chem.MolFromSmarts(res.smartsString)


def mol_to_pil(mol, highlight_atoms=None, highlight_color=None):
    d = rdMolDraw2D.MolDraw2DCairo(*MOL_SIZE)
    o = d.drawOptions()
    o.addStereoAnnotation = False
    o.bondLineWidth = 3.0
    o.padding = 0.08
    # RDKit scales the atom-label font to the canvas; raise the floor so labels
    # stay readable once the panel is reduced to a third of the page width
    o.minFontSize = 10
    o.maxFontSize = 60
    if highlight_atoms:
        c = tuple(int(highlight_color.lstrip('#')[i:i + 2], 16) / 255 for i in (0, 2, 4))
        ac = {a: c for a in highlight_atoms}
        bl, bc = [], {}
        for bond in mol.GetBonds():
            if bond.GetBeginAtomIdx() in highlight_atoms and bond.GetEndAtomIdx() in highlight_atoms:
                bl.append(bond.GetIdx())
                bc[bond.GetIdx()] = c
        d.DrawMolecule(mol, highlightAtoms=highlight_atoms, highlightAtomColors=ac,
                       highlightBonds=bl, highlightBondColors=bc)
    else:
        d.DrawMolecule(mol)
    d.FinishDrawing()
    return Image.open(io.BytesIO(d.GetDrawingText()))


def figure_structures(df, mcs_A, mcs_B):
    """Ten structures, 4 rows x 3 columns, panels (a)-(j).

    Three columns rather than five: across a full-width figure each panel then
    gets about a third of the text width instead of a fifth, which is what
    makes the structures legible in print.
    """
    top = df.sort_values('n_active', ascending=False).reset_index(drop=True)
    fig, axes = plt.subplots(4, 3, figsize=(17, 21))
    for i, (_, row) in enumerate(top.iterrows()):
        ax = axes.flat[i]
        cid, mol = int(row.PUBCHEM_CID), row.mol
        hl, col = [], None
        if cid in PAIRS:
            partner, col = PAIRS[cid]
            ref = mcs_A if frozenset([cid, partner]) == frozenset([2724411, 11057]) else mcs_B
            hl = list(mol.GetSubstructMatch(ref))
        ax.imshow(mol_to_pil(mol, hl or None, col))
        ax.axis('off')
        ax.text(0.01, 0.99, f'({string.ascii_lowercase[i]})', transform=ax.transAxes,
                fontsize=19, fontweight='bold', va='top', ha='left')
        tag = ('  [Pair A]' if cid in (2724411, 11057)
               else '  [Pair B]' if cid in (62770, 443939) else '')
        ax.set_title(f'#{i + 1}  CID {cid}{tag}\nActive: {int(row.n_active)} / 14 cell lines',
                     fontsize=16, fontweight='bold', pad=6, linespacing=1.4)
    handles = [mpatches.Patch(facecolor='#AED6F1', edgecolor='#2980B9',
                              label='Pair A shared scaffold (CID 2724411 & 11057)'),
               mpatches.Patch(facecolor='#A9DFBF', edgecolor='#1E8449',
                              label='Pair B shared scaffold (CID 62770 & 443939)')]
    for ax in axes.flat[len(top):]:        # hide the unused slots
        ax.axis('off')
    fig.legend(handles=handles, loc='lower center', ncol=2, fontsize=15,
               frameon=True, framealpha=0.95, edgecolor='#AAAAAA',
               bbox_to_anchor=(0.5, 0.012))
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    p = f'{OUT}/top10_structures_only.png'
    fig.savefig(p, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return p


def figure_heatmap(df):
    """Tanimoto similarity matrix as its own figure."""
    fps = df.fp.tolist()
    cids = df.PUBCHEM_CID.astype(int).tolist()
    sim = np.vstack([DataStructs.BulkTanimotoSimilarity(f, fps) for f in fps])
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(sim, cmap='YlOrRd', vmin=0, vmax=1)
    ax.set_xticks(range(len(cids)))
    ax.set_yticks(range(len(cids)))
    ax.set_xticklabels(cids, rotation=45, ha='right', fontsize=10)
    ax.set_yticklabels(cids, fontsize=10)
    ax.set_xlabel('PubChem CID', fontsize=11)
    ax.set_ylabel('PubChem CID', fontsize=11)
    # annotate the off-diagonal pairs the structure figure highlights
    for a, b, lab in [(2724411, 11057, 'Pair A'), (62770, 443939, 'Pair B')]:
        if a in cids and b in cids:
            i, j = cids.index(a), cids.index(b)
            ax.text(j, i, lab, ha='center', va='center', fontsize=8,
                    fontweight='bold', color='white')
    plt.colorbar(im, ax=ax, label='Tanimoto similarity', shrink=0.85, pad=0.02)
    fig.tight_layout()
    p = f'{OUT}/top10_tanimoto_heatmap.png'
    fig.savefig(p, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    off = sim[~np.eye(len(cids), dtype=bool)]
    print(f'   off-diagonal Tanimoto: median {np.median(off):.3f}, max {off.max():.3f}')
    return p


def main():
    df = load()
    print(f'loaded {len(df)} compounds')
    a = figure_structures(df, mcs_mol(df, 2724411, 11057), mcs_mol(df, 62770, 443939))
    print(f'wrote {a}')
    b = figure_heatmap(df)
    print(f'wrote {b}')


if __name__ == '__main__':
    main()
