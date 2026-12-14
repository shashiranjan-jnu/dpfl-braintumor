"""Step 9.1 (D116): Grav++ pilot against FedAvg at seed 0.

    python scripts/gravpp_pilot.py --results results --out results/tables/week26_gravpp_pilot

Pairs every run of configs/grids/week26_gravpp_pilot.yaml with the FedAvg run of week03_select_fed that has the same
scenario, privacy setting and learning rate, and reports the best validation loss (the selection criterion), the
round it was reached, balanced accuracy on the clean and the primary test set, and for Grav++ the spread of the
final aggregation weights. Writes <out>.csv and <out>.md. Seed 0 is the selection seed, so this is a pilot, not a
result for the paper.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts.primary_rescore import metrics, test_sets  # noqa: E402
from scripts.run_grid import expand  # noqa: E402
from src.run import resolve, run_id  # noqa: E402


def runs_of(grid: str) -> list[tuple[str, dict]]:
    g = yaml.safe_load(open(os.path.join(ROOT, "configs", "grids", f"{grid}.yaml")))
    return [(run_id(resolve(c)), resolve(c)) for c in expand(g)]


def key(c: dict) -> tuple:
    eps = c["dp"]["target_epsilon"] if c["dp"]["enabled"] else None
    return (c["data"]["scenario"], eps, float(c["optim"]["lr"]), int(c["train"]["seed"]))


def row(results: str, rid: str, c: dict, algo: str, clean: set, primary: set) -> dict:
    rdir = os.path.join(results, "runs", rid)
    out = {"algorithm": algo, "scenario": c["data"]["scenario"],
           "epsilon": c["dp"]["target_epsilon"] if c["dp"]["enabled"] else "no DP",
           "lr": c["optim"]["lr"], "run_id": rid}
    if not os.path.exists(os.path.join(rdir, "metrics.json")):
        return {**out, "status": "missing"}
    m = json.load(open(os.path.join(rdir, "metrics.json")))
    pred = pd.read_csv(os.path.join(rdir, "predictions.csv"))
    out.update({"status": "diverged" if m.get("diverged") else "ok",
                "best_val_loss": min(h["val_loss"] for h in m["history"]), "best_round": m["best_round"],
                "bal_acc_clean": metrics(pred, clean)["bal_acc"],
                "bal_acc_primary": metrics(pred, primary)["bal_acc"]})
    last = m["history"][-1]
    if "grav_weights" in last:
        w = last["grav_weights"]
        out.update({"grav_w_min": min(w), "grav_w_max": max(w),
                    "grav_rep_min": min(last["grav_reputation"]), "grav_rep_max": max(last["grav_reputation"])})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tables", "week26_gravpp_pilot"))
    a = ap.parse_args(argv)
    clean, primary = test_sets(a.results)
    pilot = runs_of("week26_gravpp_pilot")
    fed = {key(c): (rid, c) for rid, c in runs_of("week03_select_fed")}
    rows = []
    for rid, c in pilot:
        rows.append(row(a.results, rid, c, "Grav++", clean, primary))
        frid, fc = fed[key(c)]
        rows.append(row(a.results, frid, fc, "FedAvg", clean, primary))
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out + ".csv", index=False)
    cols = ["scenario", "epsilon", "lr", "algorithm", "status", "best_val_loss", "best_round", "bal_acc_clean",
            "bal_acc_primary", "grav_w_min", "grav_w_max", "grav_rep_min", "grav_rep_max"]
    t = df[[c for c in cols if c in df]].copy()
    with open(a.out + ".md", "w") as fh:
        fh.write("# Grav++ pilot against FedAvg, seed 0 (D116)\n\nSeed 0 is the learning-rate selection seed; "
                 "this table decides whether the full Grav++ grid is run, it is not a reported result.\n\n")
        try:
            fh.write(t.to_markdown(index=False, floatfmt=".4f"))
        except ImportError:                          # tabulate missing
            fh.write(t.to_string(index=False))
        fh.write("\n")
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
