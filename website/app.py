"""
Mitochondrial toxicity predictor -- Gradio app for Hugging Face Spaces.

Serves the RF + SVM + XGBoost consensus trained on PubChem AID 720635
(mitochondrial membrane potential disruption in HepG2 cells).
"""
import html
import json
from pathlib import Path

import gradio as gr
import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.Draw import rdMolDraw2D
from sklearn.neighbors import NearestNeighbors
from xgboost import XGBClassifier

from featurize import canonical, ecfp4

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).parent
MODELS = HERE / "models"
REPO_URL = "https://github.com/yaminichitikela"   # change to the project repo

# ── Load models once at startup ──────────────────────────────────────────────
meta = json.loads((MODELS / "meta.json").read_text())
xgb = XGBClassifier()
xgb.load_model(MODELS / "xgb.json")
CLASSIFIERS = {
    "Random Forest": joblib.load(MODELS / "rf.joblib"),
    "SVM": joblib.load(MODELS / "svm.joblib"),
    "XGBoost": xgb,
}
train_fps = np.unpackbits(np.load(MODELS / "train_fps_packed.npy"), axis=1).astype(bool)
knn = NearestNeighbors(n_neighbors=5, metric="jaccard").fit(train_fps)
AD_THRESHOLD = meta["ad_threshold"]
DEMO = meta["test_metrics"]["Consensus (RF+SVM+XGB)"]


# ── Prediction ───────────────────────────────────────────────────────────────
def mol_svg(mol, w=340, h=240):
    d = rdMolDraw2D.MolDraw2DSVG(w, h)
    d.drawOptions().useBWAtomPalette()
    d.drawOptions().padding = 0.08
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol)
    d.FinishDrawing()
    return d.GetDrawingText().replace("<?xml version='1.0' encoding='iso-8859-1'?>", "")


def bar(p):
    return (f'<div class="bar"><div class="fill" style="width:{p * 100:.1f}%"></div></div>'
            f'<span class="num">{p:.3f}</span>')


def predict(smiles):
    if not smiles or not smiles.strip():
        return '<p class="muted">Enter a SMILES string above.</p>'
    canon = canonical(smiles)
    if canon is None:
        return f'<p class="error">Could not parse <code>{html.escape(smiles)}</code> as SMILES.</p>'

    mol = Chem.MolFromSmiles(canon)
    x = ecfp4(canon).reshape(1, -1)
    probs = {name: float(clf.predict_proba(x)[0, 1]) for name, clf in CLASSIFIERS.items()}
    consensus = float(np.mean(list(probs.values())))
    active = consensus >= 0.5

    dist = float(knn.kneighbors(x.astype(bool))[0].mean())
    in_domain = dist <= AD_THRESHOLD

    rows = "".join(f"<tr><td>{n}</td><td>{bar(p)}</td></tr>" for n, p in probs.items())
    verdict = ("Predicted <b>active</b>: likely disrupts mitochondrial membrane potential"
               if active else
               "Predicted <b>inactive</b>: unlikely to disrupt mitochondrial membrane potential")
    domain = (f"Inside applicability domain (mean 5-NN Jaccard distance {dist:.3f} "
              f"&le; {AD_THRESHOLD:.3f}). The prediction is supported by similar training compounds."
              if in_domain else
              f"<b>Outside applicability domain</b> (mean 5-NN Jaccard distance {dist:.3f} "
              f"&gt; {AD_THRESHOLD:.3f}). Few similar training compounds; treat with caution.")

    return f"""
<div class="result">
  <div class="mol">{mol_svg(mol)}</div>
  <div class="info">
    <p class="verdict">{verdict}</p>
    <table class="probs">
      <tr><th>Model</th><th>P(active)</th></tr>
      {rows}
      <tr class="total"><td>Consensus (mean)</td><td>{bar(consensus)}</td></tr>
    </table>
    <p class="muted">Decision threshold 0.5 &middot; {domain}</p>
    <p class="muted mono">{html.escape(canon)} &middot; MW {Descriptors.MolWt(mol):.1f} &middot;
       {mol.GetNumHeavyAtoms()} heavy atoms</p>
  </div>
</div>"""


# ── Static content ───────────────────────────────────────────────────────────
def results_table():
    df = pd.read_csv(HERE / "data" / "mito_results.csv")
    gt = pd.read_csv(HERE / "data" / "mito_gt_results.csv")
    gt = gt[gt["CPT"] == 0.5].drop(columns="CPT")
    df = pd.concat([df, gt]).sort_values("ROC-AUC", ascending=False)
    family = {"Random Forest": "Fingerprint", "SVM": "Fingerprint", "XGBoost": "Fingerprint",
              "GCN": "GNN", "GAT": "GNN", "GIN": "GNN", "SAGE": "GNN",
              "Graphormer": "Graph Transformer", "GraphGPS": "Graph Transformer",
              "Consensus": "Ensemble (7 models)", "Consensus-Classical": "Ensemble (RF+SVM+XGB)",
              "Consensus-GNN": "Ensemble (4 GNNs)", "Consensus-GT": "Ensemble (2 GTs)"}
    head = "".join(f"<th>{c}</th>" for c in
                   ["Model", "Type", "ROC-AUC", "PR-AUC", "F1", "MCC", "Sens.", "Spec."])
    body = ""
    for _, r in df.iterrows():
        cls = ' class="ens"' if r["Model"].startswith("Consensus") else ""
        body += (f"<tr{cls}><td>{r['Model']}</td><td>{family.get(r['Model'], '')}</td>"
                 f"<td>{r['ROC-AUC']:.3f}</td><td>{r['PR-AUC']:.3f}</td><td>{r['F1']:.3f}</td>"
                 f"<td>{r['MCC']:.3f}</td><td>{r['Sensitivity']:.1f}</td>"
                 f"<td>{r['Specificity']:.1f}</td></tr>")
    return f'<div class="tablewrap"><table class="paper"><tr>{head}</tr>{body}</table></div>'


OVERVIEW = f"""
<div class="prose">
<h2>Summary</h2>
<p>Mitochondrial dysfunction is a major mechanism behind drug-induced toxicity, including
liver injury. This project trains machine-learning models to predict, from molecular structure
alone, whether a compound disrupts the <b>mitochondrial membrane potential (MMP)</b> in human
HepG2 liver cells, using noisy high-throughput screening data from Tox21
(PubChem AID&nbsp;720635).</p>
<p>Fingerprint models, four graph neural networks and two graph transformers were trained and
then combined into consensus ensembles.</p>

<div class="stats">
  <div><span class="big">0.915</span><span class="lab">ROC-AUC, best ensemble</span></div>
  <div><span class="big">0.857</span><span class="lab">PR-AUC (prevalence 0.30)</span></div>
  <div><span class="big">0.66</span><span class="lab">MCC</span></div>
  <div><span class="big">4,625</span><span class="lab">compounds after curation</span></div>
</div>

<h2>What this page contains</h2>
<ul>
  <li><b>Architecture</b>: the data pipeline and the three model families.</li>
  <li><b>Results</b>: every model on the same held-out test set (925 compounds).</li>
  <li><b>Predict</b>: a live model. Paste a SMILES string and get a prediction with an
      applicability-domain check.</li>
</ul>

<h2>Data</h2>
<p>Compounds were canonicalised with RDKit and deduplicated. Activity score &ge; 40 was labelled
active, score 0 inactive, and inconclusive compounds were removed, leaving 1,412 actives and
3,213 inactives. The test set (20%, stratified) was held out before any tuning. The training set
was downsampled to a 1:1 class ratio; validation and test sets keep the real-world 2.3:1 imbalance.</p>
</div>
"""

ARCHITECTURE = """
<div class="prose">
<h2>Pipeline</h2>
<div class="flow">
  <div class="box"><b>PubChem AID 720635</b><br>Tox21 MMP assay, HepG2</div>
  <div class="arrow">&darr;</div>
  <div class="box"><b>Curation</b><br>canonical SMILES &middot; deduplication &middot;
       active (score &ge; 40) / inactive (0) &middot; inconclusive dropped<br>
       <span class="muted">4,625 compounds</span></div>
  <div class="arrow">&darr;</div>
  <div class="box"><b>Split</b><br>20% held-out test (925) &middot; remaining 80/20 train/val &middot;
       train downsampled 1:1 (1,808)</div>
  <div class="arrow">&darr;</div>
  <div class="branches">
    <div class="box"><b>Fingerprints</b><br>ECFP4, 2048 bits<br>
         <span class="muted">Random Forest &middot; SVM (RBF) &middot; XGBoost</span></div>
    <div class="box"><b>Molecular graphs</b><br>27-dim atom, 6-dim bond features<br>
         <span class="muted">GCN &middot; GAT &middot; GIN &middot; GraphSAGE</span></div>
    <div class="box"><b>Graph transformers</b><br>global attention over atoms<br>
         <span class="muted">Graphormer &middot; GraphGPS</span></div>
  </div>
  <div class="arrow">&darr;</div>
  <div class="box"><b>Consensus</b><br>mean of predicted probabilities, threshold 0.5</div>
  <div class="arrow">&darr;</div>
  <div class="box"><b>Applicability domain</b><br>mean Jaccard distance to 5 nearest training
       compounds; flags predictions outside the training chemistry</div>
</div>

<h2>Models</h2>
<ul>
  <li><b>Fingerprint models.</b> Hyperparameters chosen by grid search on validation ROC-AUC
      (RF: 300 trees; SVM: C = 10, &gamma; = 0.01; XGBoost: depth 8, learning rate 0.1, 300 trees).</li>
  <li><b>Graph neural networks.</b> Input projection, 3 message-passing layers with batch
      normalisation and residual connections, global mean pooling and an MLP head; trained
      with binary cross-entropy.</li>
  <li><b>Graph transformers.</b> Graphormer (attention with structural encodings) and GraphGPS
      (local message passing combined with global attention).</li>
  <li><b>Ensembles.</b> Averaging probabilities across model families was consistently better
      than any single model.</li>
</ul>

<h2>Live demo model</h2>
<p>The <b>Predict</b> tab serves the RF + SVM + XGBoost consensus, because it runs in milliseconds
on a CPU. Rebuilt from the original notebook, it scores ROC-AUC {auc:.3f} and PR-AUC {ap:.3f} on the
same held-out test set. The full 7-model ensemble (0.915) needs the GNNs and is reported in
<b>Results</b>.</p>
</div>
""".format(auc=DEMO["ROC-AUC"], ap=DEMO["PR-AUC"])

RESULTS_NOTE = """
<div class="prose">
<p class="muted">Held-out test set, n = 925 (282 active). Decision threshold 0.5.
Ensemble rows are shaded. Sorted by ROC-AUC.</p>
</div>
"""

FINDINGS = """
<div class="prose">
<h2>Observations</h2>
<ul>
  <li>Graph models and fingerprint models perform similarly on their own (ROC-AUC 0.88&ndash;0.90).
      Combining them gives the largest gain.</li>
  <li>Restricted to the 514 test compounds inside the applicability domain, the consensus reaches
      ROC-AUC 0.934 and MCC 0.74, so the model knows when it is reliable.</li>
  <li>A BRICS fragment analysis of compounds active in both the HepG2 mitochondrial summary assay
      and caspase-3/7 activation highlights phenols, long alkyl chains and lipophilic cations (quaternary ammonium,
      imidazolium), consistent with known mitochondrial accumulation mechanisms.</li>
  <li><b>Limitation:</b> the same models transferred to clinical drug-induced liver injury labels
      reach only about 0.68 ROC-AUC. A single in-vitro assay captures one mechanism, not the
      whole clinical outcome.</li>
</ul>
</div>
"""

EXAMPLES = [
    ["CCCCCCCCCCCCCCCCCC[N+](C)(C)Cc1ccccc1.[Cl-]"],   # benzyldimethylstearylammonium, active
    ["CCCCCCCCCCn1cc[n+](C)c1.[Br-]"],                 # decyl-methylimidazolium, active
    ["Oc1ccc2c(c1)-c1ccccc1C2"],                       # 2-hydroxyfluorene, active
    ["COC(=O)C(C)(C)C"],                               # methyl pivalate, inactive
    ["O=C1CC[C@H](C(=O)N2CCCCC2)N1"],                  # pyroglutamyl piperidine, inactive
    ["CCCC(=O)OCCC(C)CCC=C(C)C"],                      # citronellyl butyrate, inactive
]

CSS = """
.gradio-container { max-width: 960px !important; margin: auto; }
h1, h2, .prose h2 { font-family: 'Source Serif 4', Georgia, serif; font-weight: 600; }
.prose { line-height: 1.6; font-size: 15px; }
.prose h2 { font-size: 20px; margin: 22px 0 8px; border-bottom: 1px solid var(--border-color-primary);
            padding-bottom: 4px; }
.muted { color: var(--body-text-color-subdued); font-size: 13px; }
.mono { font-family: ui-monospace, Menlo, monospace; word-break: break-all; }
.error { color: var(--body-text-color); border-left: 3px solid var(--body-text-color); padding-left: 8px; }
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px;
         margin: 18px 0; }
.stats div { border: 1px solid var(--border-color-primary); padding: 12px; border-radius: 4px; }
.stats .big { display: block; font-size: 28px; font-family: 'Source Serif 4', Georgia, serif; }
.stats .lab { font-size: 12px; color: var(--body-text-color-subdued); }
.flow { display: flex; flex-direction: column; align-items: center; gap: 2px; margin: 12px 0; }
.box { border: 1px solid var(--body-text-color); border-radius: 4px; padding: 10px 14px;
       text-align: center; max-width: 560px; width: 100%; font-size: 14px; background: var(--background-fill-primary); }
.branches { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; width: 100%; }
.branches .box { max-width: none; }
.arrow { font-size: 18px; color: var(--body-text-color-subdued); line-height: 1.2; }
@media (max-width: 640px) { .branches { grid-template-columns: 1fr; } }
.tablewrap { overflow-x: auto; }
table.paper, table.probs, table.paper th, table.paper td, table.probs th, table.probs td {
  border-left: none !important; border-right: none !important; }
table.paper, table.probs { border: none !important; }
table.paper { border-collapse: collapse; width: 100%; font-size: 14px; }
table.paper th { border-top: 2px solid var(--body-text-color); border-bottom: 1px solid var(--body-text-color);
                 text-align: left; padding: 6px 8px; font-weight: 600; }
table.paper td { padding: 5px 8px; border-bottom: 1px solid var(--border-color-primary);
                 font-variant-numeric: tabular-nums; }
table.paper tr.ens td { background: var(--background-fill-secondary); }
table.paper tr:last-child td { border-bottom: 2px solid var(--body-text-color); }
.result { display: flex; gap: 20px; flex-wrap: wrap; align-items: flex-start; margin-top: 8px; }
.result .mol { background: #fff; border: 1px solid var(--border-color-primary); border-radius: 4px; }
.result .info { flex: 1; min-width: 260px; }
.verdict { font-size: 16px; margin: 0 0 10px; }
table.probs { border-collapse: collapse; width: 100%; font-size: 14px; }
table.probs th { text-align: left; border-bottom: 1px solid var(--body-text-color); padding: 4px 6px; }
table.probs td { padding: 5px 6px; border-bottom: 1px solid var(--border-color-primary); white-space: nowrap; }
table.probs tr.total td { font-weight: 600; border-top: 1px solid var(--body-text-color); }
.bar { display: inline-block; width: 140px; height: 8px; background: var(--border-color-primary);
       border-radius: 4px; vertical-align: middle; overflow: hidden; }
.bar .fill { height: 100%; background: var(--body-text-color); border-radius: 4px; }
.num { margin-left: 8px; font-variant-numeric: tabular-nums; }
footer { display: none !important; }
"""

THEME = gr.themes.Monochrome(
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_sm,
)

with gr.Blocks(title="Mitochondrial Toxicity Prediction") as demo:
    gr.Markdown(
        "# Predicting Mitochondrial Toxicity from Molecular Structure\n"
        "Graph neural networks, graph transformers and fingerprint models on Tox21 HTS data "
        f"&middot; Yamini Chitikela &middot; [Code]({REPO_URL})"
    )
    with gr.Tabs():
        with gr.Tab("Overview"):
            gr.HTML(OVERVIEW)
        with gr.Tab("Architecture"):
            gr.HTML(ARCHITECTURE)
        with gr.Tab("Results"):
            gr.HTML(results_table())
            gr.HTML(RESULTS_NOTE)
            gr.Image(value=str(HERE / "figures" / "roc_pr.png"), show_label=False,
                     interactive=False)
            gr.HTML(FINDINGS)
        with gr.Tab("Predict"):
            gr.Markdown("Paste a SMILES string, or pick one of the held-out test compounds below "
                        "(the first three are known actives, the last three known inactives).")
            with gr.Row():
                smiles_in = gr.Textbox(label="SMILES", placeholder="e.g. Oc1ccc2c(c1)-c1ccccc1C2",
                                       scale=4)
                go = gr.Button("Predict", variant="primary", scale=1)
            out = gr.HTML()
            gr.Examples(EXAMPLES, inputs=smiles_in, outputs=out, fn=predict,
                        run_on_click=True, cache_examples=False)
            go.click(predict, smiles_in, out)
            smiles_in.submit(predict, smiles_in, out)

if __name__ == "__main__":
    demo.launch(theme=THEME, css=CSS)
