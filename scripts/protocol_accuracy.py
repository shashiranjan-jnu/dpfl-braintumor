"""Effect of the evaluation protocol on the reported metric (D149, comparison with previous work). CPU only, seconds.

    python scripts/protocol_accuracy.py [--results results] [--out results/tables/week28_protocol_accuracy]

Previous studies on the same compilation report plain accuracy on unscreened test sets; this paper reports balanced
accuracy on the 602-image primary set. For the central models without DP at the reported learning rate (0.02) and,
for reference, central record-level DP at epsilon 8 and patient sampling at epsilon 32 at their selected rates, this
script recomputes from the stored predictions (results/runs/<run_id>/predictions.csv, seeds 1 to 5) plain accuracy
and balanced accuracy on the full test set (813 images, before any screening), the clean set (747) and the primary
set (602). Runs come from the frozen tables week23_primary_per_run.csv (no DP) and week18_tuned_per_run.csv (DP), so they are
exactly the reported runs;
primary balanced accuracy is checked against the frozen value of each run. Seed means with t-based 95% intervals (sample standard deviation over seeds).

Outputs: <out>_per_run.csv, <out>.csv, <out>.md
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.class_sensitivity import PROB  # noqa: E402
from scripts.primary_rescore import metrics, t_ci, test_sets  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def accuracy(pred: pd.DataFrame, ids: set | None) -> float:
    p = pred if ids is None else pred[pred.image_id.isin(ids)]
    return float((p[PROB].values.argmax(1) == p.y.values).mean())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tables", "week28_protocol_accuracy"))
    a = ap.parse_args(argv)
    clean, primary = test_sets(a.results)
    # central without DP at the reported learning rate 0.02 (frozen primary table), and the two DP arms at their
    # selected learning rates (week18_tuned_per_run.csv, which = selected)
    base = pd.read_csv(os.path.join(a.results, "tables", "week23_primary_per_run.csv"))
    base = base[(base["cfg.fl.mode"] == "central") & (base["cfg.data.scenario"] == "natural3")
                & (~base["cfg.dp.enabled"].astype(bool)) & (base["cfg.train.seed"] >= 1)
                & ((base["cfg.optim.lr"] - 0.02).abs() < 1e-12)]
    jobs = [("Central, no DP", r.run_id, r["cfg.optim.lr"], int(r["cfg.train.seed"]), r["primary.bal_acc"])
            for _, r in base.iterrows()]
    tuned = pd.read_csv(os.path.join(a.results, "tables", "week18_tuned_per_run.csv"))
    tuned = tuned[tuned.which == "selected"]
    for src, name in (("record level, eps 8", "Central, record-level DP, epsilon 8"),
                      ("patient sampling, eps 32", "Central, patient-level DP, epsilon 32")):
        jobs += [(name, r.run_id, r.lr, int(r.seed), r.primary) for _, r in tuned[tuned.arm == src].iterrows()]
    recs = []
    for name, rid, lr, seed, prim_ref in jobs:
        pred = pd.read_csv(os.path.join(a.results, "runs", rid, "predictions.csv"))
        assert len(pred) == 813, rid
        prim = metrics(pred, primary)
        assert abs(prim["bal_acc"] - prim_ref) < 1e-9, (rid, prim["bal_acc"], prim_ref)
        recs.append({"arm": name, "lr": lr, "seed": seed, "run_id": rid,
                     "full_acc": accuracy(pred, None), "full_bal_acc": metrics(pred, set(pred.image_id))["bal_acc"],
                     "clean_acc": accuracy(pred, clean), "clean_bal_acc": metrics(pred, clean)["bal_acc"],
                     "primary_acc": accuracy(pred, primary), "primary_bal_acc": prim["bal_acc"]})
    d = pd.DataFrame(recs)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    d.to_csv(a.out + "_per_run.csv", index=False)
    cols = ["full_acc", "full_bal_acc", "clean_acc", "clean_bal_acc", "primary_acc", "primary_bal_acc"]
    rows = []
    for name, g in d.groupby("arm", sort=False):
        row = {"arm": name, "lr": g.lr.iloc[0], "n_seeds": len(g)}
        for c in cols:
            row[c], row[c + "_lo"], row[c + "_hi"] = t_ci(g[c].values)
        rows.append(row)
    s = pd.DataFrame(rows)
    s.to_csv(a.out + ".csv", index=False)
    head = ("| Arm | lr | Seeds | Accuracy, full (813) | Balanced accuracy, full | Accuracy, clean (747) | "
            "Balanced accuracy, clean | Accuracy, primary (602) | Balanced accuracy, primary |")
    L = ["# Evaluation protocol and reported metric (D149)", "", head, "|---|---|---|---|---|---|---|---|---|"]
    for _, r in s.iterrows():
        cells = [f"{r[c]:.3f} ({r[c + '_lo']:.3f} to {r[c + '_hi']:.3f})" for c in cols]
        L.append(f"| {r.arm} | {r.lr:g} | {r.n_seeds} | " + " | ".join(cells) + " |")
    L += ["", "Seed means with t-based 95% intervals, recomputed from stored predictions; full = test split before "
          "screening, clean = after the NCC check, primary = after the five-level screen and patient grouping."]
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    return s


if __name__ == "__main__":
    main()
