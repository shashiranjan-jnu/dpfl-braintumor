"""Step 7.2: re-score every stored model on the screened-clean test subsets (D76). CPU, no training.

    python scripts/screen_rescore.py --screen results/screen --out results/tables/week17_screened_clean

For each run and regime of week07_ncc_sensitivity_per_run.csv (seeds 1 to 5, the selection of the main tables,
regimes as in scripts/class_sensitivity.py), the balanced accuracy is recomputed from predictions.csv on four sets:
all 813 test images, the v1 clean set (results/ncc/contaminated_test_ids.txt removed) and, for each level l, the
test images screened clean at level l (no match at any level up to l with an image of another split, from
results/screen/contamination.csv). Seed means with t-based 95% intervals. The models themselves are unchanged:
validation images matched to training images still influenced the choice of the released round.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.class_sensitivity import CLASSES, PROB, regime, t_ci  # noqa: E402
from src.screen.screen import LEVELS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def bal_acc(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean([(p[y == c] == c).mean() for c in range(len(CLASSES)) if (y == c).any()]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--screen", default=os.path.join(ROOT, "results", "screen"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tables", "week17_screened_clean"))
    a = ap.parse_args(argv)
    con = pd.read_csv(os.path.join(a.screen, "contamination.csv"))
    con = con[con.split == "test"]
    v1 = set(open(os.path.join(a.results, "ncc", "contaminated_test_ids.txt")).read().splitlines()) - {""}
    sets = {"all": set(con.image_id), "v1_clean": set(con.image_id) - v1}
    for k, lv in enumerate(LEVELS):
        sets[f"clean_{lv}"] = set(con.image_id[~con.level.isin(LEVELS[:k + 1])])
    if "stem_crosses_splits" in con:                               # recalibrated file (D78): stem sensitivity
        sets["clean_L4_and_stem"] = sets["clean_L4"] - set(con.image_id[con.stem_crosses_splits.astype(bool)])
    runs = pd.read_csv(os.path.join(a.results, "tables", "week07_ncc_sensitivity_per_run.csv"))
    runs = runs[runs["cfg.train.seed"] >= 1]
    recs = []
    for _, r in runs.iterrows():
        reg = regime(r)
        if reg is None:
            continue
        pred = pd.read_csv(os.path.join(a.results, "runs", r.run_id, "predictions.csv"))
        y, p = pred.y.values, pred[PROB].values.argmax(1)
        rec = {"regime": reg, "seed": int(r["cfg.train.seed"]), "run_id": r.run_id}
        for name, ids in sets.items():
            m = pred.image_id.isin(ids).values
            rec[name] = bal_acc(y[m], p[m])
        assert abs(rec["v1_clean"] - r["clean.bal_acc"]) < 1e-9, (r.run_id, rec["v1_clean"], r["clean.bal_acc"])
        recs.append(rec)
    df = pd.DataFrame(recs)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out + "_per_run.csv", index=False)
    sizes = {k: len(v) for k, v in sets.items()}
    rows = []
    for reg, g in df.groupby("regime", sort=False):
        row = {"regime": reg, "n_seeds": len(g)}
        for k in sets:
            row[k], row[k + "_lo"], row[k + "_hi"] = t_ci(g[k].values)
            row[k + "_minus_v1"] = float((g[k] - g["v1_clean"]).mean())
        rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(a.out + ".csv", index=False)
    cols = list(sets)
    lines = ["| Regime | n | " + " | ".join(f"{c} ({sizes[c]})" for c in cols) + " |", "|---|---|" + "---|" * len(cols)]
    for _, r in s.iterrows():
        lines.append(f"| {r.regime} | {r.n_seeds} | " +
                     " | ".join(f"{r[c]:.3f} ({r[c + '_lo']:.3f} to {r[c + '_hi']:.3f})" for c in cols) + " |")
    md = "\n".join(lines) + ("\n\nBalanced accuracy on the clean test sets, seed means with 95% t-intervals; the "
                             "number of test images of each set is in brackets. clean_Lk keeps the test images "
                             "with no match up to level Lk with an image of another split (Step 7.2); "
                             "clean_L4_and_stem also drops Figshare images whose id stem crosses splits (D78).\n")
    open(a.out + ".md", "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
