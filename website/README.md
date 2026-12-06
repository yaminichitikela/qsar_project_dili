---
title: Mitochondrial Toxicity Prediction
emoji: 🧪
colorFrom: gray
colorTo: gray
sdk: gradio
sdk_version: 6.29.1
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Predict mitochondrial toxicity from SMILES (GNN + ensembles)
---

# Predicting Mitochondrial Toxicity from Molecular Structure

Predicts whether a compound disrupts mitochondrial membrane potential in HepG2
cells (Tox21, PubChem AID 720635) from its SMILES string.

- **Best ensemble** (fingerprint models + 4 GNNs): ROC-AUC 0.915, PR-AUC 0.857 on a
  925-compound held-out test set.
- **Live demo model**: RF + SVM + XGBoost consensus on ECFP4 fingerprints
  (ROC-AUC 0.893), with an applicability-domain check (5-NN Jaccard distance).

## Files

| Path | What it is |
|---|---|
| `app.py` | Gradio app: Overview, Architecture, Results, Predict |
| `featurize.py` | ECFP4 fingerprint (radius 2, 2048 bits), shared by training and app |
| `models/` | Trained RF, SVM, XGBoost, training fingerprints for the domain check, metrics |
| `data/` | Test-set results tables and the held-out test compounds |
| `figures/roc_pr.png` | ROC and precision-recall curves |
| `training/build_models.py` | Rebuilds `models/` from the original assay data |
| `training/make_figures.py` | Redraws `figures/roc_pr.png` |

`training/` reads from the parent project (`../qsar_prediction/mito/`) and is not
needed to run the Space.

## Run locally

```bash
pip install -r requirements.txt
python app.py        # open http://127.0.0.1:7860
```
