"""Build the feature list each rung-E run should use, per endpoint x category."""
from __future__ import annotations
import re, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from ehp_common import resolve_arm, pool_columns          # noqa: E402

SI = Path("/Users/yamini/Desktop/projects/qsar casepase/qsar_prediction/"
          "liver/expandedtox21data/hp6c00052_si_002.xlsx")
OUT = Path("data/published_features")

# (endpoint, arm) -> (Table S5 column, n_assay, n_bits) from Excel Table S4
SPEC = {
    ("DILI", "structure"):           ("DICT_Structure only (140)",            0, 140),
    ("DILI", "assay_new_only"):      ("DILI_Assay only (new) (40)",          40,   0),
    ("DILI", "assay_old_only"):      ("DILI_Assay only (old) (60)",          60,   0),
    ("DILI", "assay_new_structure"): ("DILI_Assay (new) + Structure (160)",  71,  89),
    ("DILI", "assay_old_structure"): ("DILI_Assay (old) + Structure (160)",  67,  93),
    ("DICT", "structure"):           ("DICT_Structure only (100)",            0, 100),
    ("DICT", "assay_new_only"):      ("DICT_Assay only (new) (20)",          20,   0),
    ("DICT", "assay_old_only"):      ("DICT_Assay only (old) (60)",          60,   0),
    ("DICT", "assay_new_structure"): ("DICT_Assay (new) + Structure (60)",   23,  37),
    ("DICT", "assay_old_structure"): ("DICT_Assay (old) + Structure (60)",   18,  42),
}


def main() -> int:
    s5 = pd.read_excel(SI, "Excel Table S5", header=2)
    s5.columns = [str(c).strip() for c in s5.columns]
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{'endpoint / category':32}{'assay':>7}{'bits':>6}{'total':>7}  source")
    for (ep, arm), (col, n_assay, n_bits) in SPEC.items():
        published = [str(x).strip() for x in s5[col].dropna() if str(x).strip()]
        their_assay = [f for f in published if f.startswith("tox21.")]
        their_bits = [f for f in published if re.fullmatch(r"V\d+", f)]
        if len(their_assay) != n_assay or len(their_bits) != n_bits:
            raise SystemExit(
                f"{ep}/{arm}: Table S5 column {col!r} has "
                f"{len(their_assay)} assays + {len(their_bits)} bits, "
                f"expected {n_assay} + {n_bits} from Table S4")

        a = resolve_arm(arm, ep)
        pool = pool_columns(pd.read_csv(a.data, nrows=2), a.pool)
        pool_set = set(pool)

        missing = [f for f in their_assay if f not in pool_set]
        if missing:
            raise SystemExit(f"{ep}/{arm}: assays absent from our pool: {missing[:5]}")

        # our own bits, their method (XGBoost gain) over this arm's own pool,
        # taking the number of bits they report
        bits = []
        if n_bits:
            sel = pd.read_csv(a.selection).dropna(subset=["gain_rank"])
            sel = sel[sel.feature.isin(pool_set)]
            ranked = (sel[sel.feature.str.fullmatch(r"V\d+")]
                        .sort_values("gain_rank").feature.tolist())
            if len(ranked) < n_bits:
                raise SystemExit(f"{ep}/{arm}: only {len(ranked)} ranked bits, "
                                 f"need {n_bits}")
            bits = ranked[:n_bits]

        chosen = set(their_assay) | set(bits)
        # keep the pool's column order so the feature block is reproducible
        feats = [c for c in pool if c in chosen]
        if len(feats) != n_assay + n_bits:
            raise SystemExit(f"{ep}/{arm}: built {len(feats)} features, "
                             f"expected {n_assay + n_bits}")

        p = OUT / f"{ep}_{arm}.csv"
        pd.DataFrame({"feature": feats}).to_csv(p, index=False)
        src = ("their assay list" if not n_bits else
               "our bits at their count" if not n_assay else
               "their assays + our bits at their count")
        print(f"{ep + ' ' + arm:32}{n_assay:>7}{n_bits:>6}{len(feats):>7}  {src}")
    print(f"\nwrote {len(SPEC)} feature lists to {OUT}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
