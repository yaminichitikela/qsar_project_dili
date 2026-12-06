"""Remove the architecture winner's curse from our own numbers."""
import glob, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

AG = "results/assay_graph"
# candidate pool per endpoint: every variant that does not use assay data plus
# every variant that does, so the pool itself is not a post-hoc shortlist
POOL = {
    "dict": ["dict_graph", "dict_hybrid_bits",
             "dict_new_hybrid_assay", "dict_new_hybrid_both", "dict_new_fp_assay",
             "dict_old_hybrid_assay", "dict_old_hybrid_both", "dict_old_fp_assay"],
    "dili": ["dili_graph", "dili_hybrid_bits",
             "dili_new_hybrid_assay", "dili_new_hybrid_both", "dili_new_fp_assay",
             "dili_old_hybrid_assay", "dili_old_hybrid_both", "dili_old_fp_assay"],
}

for ep, tags in POOL.items():
    log = {t: pd.read_csv(f"{AG}/{t}/train_log.csv").set_index("repeat")
           for t in tags}
    test = {t: {int(f.split("repeat_")[1][:2]): pd.read_csv(f)
                for f in sorted(glob.glob(f"{AG}/{t}/repeat_*_test.csv"))}
            for t in tags}
    picked, aucs = [], []
    for k in range(1, 21):
        best = max(tags, key=lambda t: log[t].loc[k, "val_auc"])
        d = test[best][k]
        picked.append(best)
        aucs.append(roc_auc_score(d.y, d.p))
    a = np.array(aucs)
    print(f"\n=== {ep.upper()}: variant chosen per repeat on VALIDATION AUC only ===")
    print(f"  held-out test AUC {a.mean():.3f} +/- {a.std(ddof=1):.3f} over 20 repeats")
    vc = pd.Series(picked).value_counts()
    print("  chosen: " + ", ".join(f"{t.replace(ep+'_','')} x{n}" for t, n in vc.items()))
    print("  for reference, each variant's own test AUC (a MAXIMUM if cherry-picked):")
    for t in tags:
        v = np.array([roc_auc_score(test[t][k].y, test[t][k].p) for k in range(1, 21)])
        print(f"    {t.replace(ep+'_',''):20s} {v.mean():.3f}")
