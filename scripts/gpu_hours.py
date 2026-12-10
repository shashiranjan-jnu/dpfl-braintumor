"""Step 8.8: total training time of the runs in a frozen manifest (fills the GPU-hours sentence of Setup).

    python scripts/gpu_hours.py --results results --version v2.3 --out results/tables/week25_gpu_hours

Sums `train_seconds` from results/runs/<run_id>/metrics.json over the run ids listed in
FROZEN_MANIFEST_<version>.json, per grid and in total. A run id listed in more than one grid is counted once in the
total. Training time is the wall-clock time of the training loop on one GPU, so the total in hours is GPU hours
of training. Screening, audits and analysis notebooks are not included. Writes <out>.csv and <out>.md.
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def gpu_hours(results: str, version: str) -> tuple[pd.DataFrame, dict]:
    man = json.load(open(os.path.join(results, f"FROZEN_MANIFEST_{version}.json")))
    rows, seen, missing = [], {}, []
    for grid, g in man["grids"].items():
        secs = []
        for rid in g.get("run_ids", []):
            f = os.path.join(results, "runs", rid, "metrics.json")
            if not os.path.exists(f):
                missing.append(rid)
                continue
            t = json.load(open(f)).get("train_seconds")
            if t is None:
                missing.append(rid)
                continue
            secs.append(float(t))
            seen[rid] = float(t)
        rows.append({"grid": grid, "group": g.get("group", ""), "n_runs": len(g.get("run_ids", [])),
                     "n_timed": len(secs), "hours": sum(secs) / 3600})
    df = pd.DataFrame(rows)
    total = {"version": version, "n_listed": int(df.n_runs.sum()), "n_unique_timed": len(seen),
             "n_missing": len(set(missing)), "hours_total": sum(seen.values()) / 3600,
             "hours_first_608_reported_earlier": 58.7}
    return df, total


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--version", default="v2.3")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tables", "week25_gpu_hours"))
    a = ap.parse_args(argv)
    df, total = gpu_hours(a.results, a.version)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out + ".csv", index=False)
    with open(a.out + ".md", "w") as fh:
        fh.write(f"# Training time of the runs in manifest {a.version}\n\n")
        fh.write("| Grid | Group | Runs | Timed | Hours |\n|---|---|---|---|---|\n")
        for r in df.itertuples():
            fh.write(f"| {r.grid} | {r.group} | {r.n_runs} | {r.n_timed} | {r.hours:.1f} |\n")
        fh.write(f"\nRuns listed {total['n_listed']}, unique runs timed {total['n_unique_timed']}, "
                 f"missing {total['n_missing']}. Total training time {total['hours_total']:.1f} GPU hours "
                 "(sum of train_seconds; each run trained on one GPU).\n")
    json.dump(total, open(a.out + ".json", "w"), indent=1)
    print(df.to_string(index=False))
    print(json.dumps(total, indent=1))


if __name__ == "__main__":
    main()
