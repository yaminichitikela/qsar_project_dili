"""Molecule featurization shared by training and the web app.

ECFP4 = Morgan fingerprint, radius 2, 2048 bits -- the same encoding used in
qsar_prediction/mito/qsar_mito.ipynb.
"""
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

N_BITS = 2048
_morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=N_BITS)


def canonical(smi):
    """Return the RDKit canonical SMILES, or None if it cannot be parsed."""
    mol = Chem.MolFromSmiles(str(smi).strip())
    return Chem.MolToSmiles(mol) if mol else None


def ecfp4(smi):
    """2048-bit ECFP4 as a float32 vector, or None for an invalid SMILES."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return _morgan.GetFingerprintAsNumPy(mol).astype(np.float32)
