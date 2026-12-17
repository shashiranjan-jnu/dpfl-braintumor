"""Step 7.8: Holm-corrected tests within the primary Phase 7 families (D89). CPU only.

    python scripts/phase7_stats.py --results results --out results/tables/week21_phase7_stats

Balanced accuracy on the primary test set (D81, D82), seeds 1 to 5, at the selected learning rates
(results/tables/week18_tuned_per_run.csv). Seeds are independent trainings, so arms are compared with Welch's t-test
(two-sided). Families, fixed before this script was run:
  slice cap      at per-patient epsilon 32 (k_max = 32 data): each slice cap (m 1, 2, 4, 8) and record level
                 calibrated to the same per-patient epsilon, against patient sampling (5 tests)
  record level   at record epsilon 8 (no per-patient guarantee), against patient sampling at epsilon 16, 32 and 64
                 (3 tests; a comparison of accuracy only, the guarantees differ)
The matched explanation comparisons are corrected within their own families by scripts/xai_v2.py. Holm within each
family; the client-count family (Step 7.5) was cut (D84).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.xai_v2 import holm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K = " (k_max 32 data)"
FAMILIES = {
    "slice cap vs patient sampling, per-patient eps 32": (
        "patient sampling, eps 32" + K,
        ["slice cap m 1, sigma 6.2604" + K, "slice cap m 2, sigma 11.7333" + K, "slice cap m 4, sigma 18.4543" + K,
         "slice cap m 8, sigma 20.7770" + K, "record level, sigma 20.8133" + K]),
    "record eps 8 vs patient sampling": (
        "record level, eps 8", ["patient sampling, eps 16", "patient sampling, eps 32", "patient sampling, eps 64"]),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tables", "week21_phase7_stats"))
    a = ap.parse_args(argv)
    d = pd.read_csv(os.path.join(a.results, "tables", "week18_tuned_per_run.csv"))
    d = d[d.which == "selected"]
    rows = []
    for fam, (ref, others) in FAMILIES.items():
        r = d[d.arm == ref].primary.values
        block = []
        for o in others:
            v = d[d.arm == o].primary.values
            t = stats.ttest_ind(v, r, equal_var=False)
            # Welch-Satterthwaite 95% CI of the difference (arm minus reference), D148
            va, vr = v.var(ddof=1) / len(v), r.var(ddof=1) / len(r)
            dof = (va + vr) ** 2 / (va ** 2 / (len(v) - 1) + vr ** 2 / (len(r) - 1))
            half = stats.t.ppf(0.975, dof) * np.sqrt(va + vr)
            diff = v.mean() - r.mean()
            block.append({"family": fam, "reference": ref, "arm": o, "n_ref": len(r), "n_arm": len(v),
                          "mean_ref": r.mean(), "mean_arm": v.mean(), "diff": diff, "t": t.statistic,
                          "p": t.pvalue, "ci95_lo": diff - half, "ci95_hi": diff + half})
        ps = holm(np.array([b["p"] for b in block]))
        for b, p in zip(block, ps):
            b["p_holm"] = p
        rows += block
    s = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    s.to_csv(a.out + ".csv", index=False)
    lines = ["| Family | Reference | Arm | Reference mean | Arm mean | Difference | 95% CI | p | p (Holm) |",
             "|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r.family} | {r.reference} | {r.arm} | {r.mean_ref:.3f} | {r.mean_arm:.3f} | {r['diff']:+.3f} | "
              f"{r.ci95_lo:+.3f} to {r.ci95_hi:+.3f} | {r.p:.3g} | {r.p_holm:.3g} |" for _, r in s.iterrows()]
    md = "\n".join(lines) + ("\n\nBalanced accuracy on the primary test set, seeds 1 to 5 per arm, Welch t-test, "
                             "Welch-Satterthwaite 95% CI of the difference, Holm within each family.\n")
    open(a.out + ".md", "w").write(md)
    print(md)
    return s


if __name__ == "__main__":
    main()
