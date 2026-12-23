"""Accuracy, precision, recall and F1 of PLAX-FL for the comparison with published results (D167). CPU only, seconds.

    python scripts/comparison_metrics.py [--results results] [--out results/tables/week29_comparison_metrics]

Published brain tumour MRI classifiers report plain accuracy with precision, recall and F1, whereas this paper reports
balanced accuracy. The script recomputes the four metrics from the stored predictions (results/runs/<run_id>/
predictions.csv, seeds 1 to 5) on the unscreened test split (813 images) and on the primary test set (602 images).
Precision, recall and F1 are macro averages over the four classes, so macro recall equals balanced accuracy, which is
checked against the frozen value of each run. A class that is never predicted has precision 0.

Runs come from the frozen tables week23_primary_per_run.csv (central and FedAvg without DP, FedAvg with record-level DP)
and week18_tuned_per_run.csv (central DP at the selected learning rate), so they are the runs behind Tables 3 and 4. The 10-client arms are the
Dirichlet 0.5 partition of Table 6 at its selected learning rates (D168).
Seed means with t-based 95% intervals. Outputs: <out>_per_run.csv, <out>.csv, <out>.md
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.class_sensitivity import PROB  # noqa: E402
from scripts.primary_rescore import t_ci, test_sets  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = ["accuracy", "precision", "recall", "f1"]


def macro_metrics(pred: pd.DataFrame) -> dict:
    y, p = pred.y.values, pred[PROB].values.argmax(1)
    pr, rc, f1 = [], [], []
    for c in range(len(PROB)):
        tp, n_pred, n_true = ((p == c) & (y == c)).sum(), (p == c).sum(), (y == c).sum()
        a, b = tp / n_pred if n_pred else 0.0, tp / n_true
        pr.append(a), rc.append(b), f1.append(2 * a * b / (a + b) if a + b else 0.0)
    return {"accuracy": float((p == y).mean()), "precision": float(np.mean(pr)), "recall": float(np.mean(rc)),
            "f1": float(np.mean(f1))}


def jobs(results: str) -> list:
    d = pd.read_csv(os.path.join(results, "tables", "week23_primary_per_run.csv"))
    d = d[d["cfg.data.scenario"].isin(["natural3", "dir0.5_k10"]) & (d["cfg.train.seed"] >= 1)]
    nat = d["cfg.data.scenario"] == "natural3"   # 3 clients, one source each; the other partition has 10 clients
    noise = d["cfg.fl.weight_noise"].fillna(0) > 0
    dp, lr = d["cfg.dp.enabled"].astype(bool), d["cfg.optim.lr"]
    fed = (d["cfg.fl.mode"] == "federated") & (d["cfg.fl.algorithm"] == "fedavg") & ~noise & d["cfg.fl.local_client"].isna()
    out = []
    for name, m in (("Central, no DP", nat & (d["cfg.fl.mode"] == "central") & ~dp & np.isclose(lr, 0.02)),
                    ("FedAvg, no DP", nat & fed & ~dp & np.isclose(lr, 0.01)),
                    ("FedAvg, record-level DP, epsilon 8", nat & fed & dp & (d["cfg.dp.target_epsilon"] == 8)
                     & (d["cfg.dp.unit"] != "unit") & np.isclose(lr, 0.01)),
                    ("FedAvg, 10 clients, no DP", ~nat & fed & ~dp & np.isclose(lr, 0.01)),
                    ("FedAvg, 10 clients, record-level DP, epsilon 8", ~nat & fed & dp
                     & (d["cfg.dp.target_epsilon"] == 8) & (d["cfg.dp.unit"] != "unit") & np.isclose(lr, 0.003))):
        out += [(name, r.run_id, r["cfg.optim.lr"], int(r["cfg.train.seed"]), r["primary.bal_acc"])
                for _, r in d[m].iterrows()]
    t = pd.read_csv(os.path.join(results, "tables", "week18_tuned_per_run.csv"))
    t = t[t.which == "selected"]
    for arm, name in (("record level, eps 8", "Central, record-level DP, epsilon 8"),
                      ("patient sampling, eps 32", "Central, patient-level DP, epsilon 32")):
        out += [(name, r.run_id, r.lr, int(r.seed), r.primary) for _, r in t[t.arm == arm].iterrows()]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tables", "week29_comparison_metrics"))
    a = ap.parse_args(argv)
    _, primary = test_sets(a.results)
    recs = []
    for name, rid, lr, seed, ref in jobs(a.results):
        pred = pd.read_csv(os.path.join(a.results, "runs", rid, "predictions.csv"))
        assert len(pred) == 813, rid
        for test, p in (("unscreened", pred), ("primary", pred[pred.image_id.isin(primary)])):
            m = macro_metrics(p)
            if test == "primary":
                assert len(p) == 602 and abs(m["recall"] - ref) < 1e-9, (rid, m["recall"], ref)
            recs.append({"arm": name, "test": test, "n_test": len(p), "lr": lr, "seed": seed, "run_id": rid, **m})
    d = pd.DataFrame(recs)
    d.to_csv(a.out + "_per_run.csv", index=False)
    rows = []
    for (name, test), g in d.groupby(["arm", "test"], sort=False):
        assert len(g) == 5, (name, test, len(g))
        row = {"arm": name, "test": test, "n_test": g.n_test.iloc[0], "lr": g.lr.iloc[0], "n_seeds": len(g)}
        for c in METRICS:
            row[c], row[c + "_lo"], row[c + "_hi"] = t_ci(g[c].values)
        rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(a.out + ".csv", index=False)
    L = ["# Comparison metrics of PLAX-FL (D167)", "", "| Arm | Test set | Images | Accuracy | Precision | Recall | F1 |",
         "|---|---|---|---|---|---|---|"]
    L += [f"| {r.arm} | {r.test} | {r.n_test} | "
          + " | ".join(f"{r[c]:.3f} ({r[c + '_lo']:.3f} to {r[c + '_hi']:.3f})" for c in METRICS) + " |"
          for _, r in s.iterrows()]
    L += ["", "Means over seeds 1 to 5 with t-based 95% intervals. Precision, recall and F1 are macro averages, so recall "
          "equals balanced accuracy."]
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    return s


if __name__ == "__main__":
    main()
