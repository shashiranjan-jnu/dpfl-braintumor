"""Seed 1 to 5 results at the selected learning rates, on the three clean test sets (D75, D77, D83). CPU only.

    python scripts/tuned_summary.py --results results --out results/tables/week18_tuned

For every configuration of the follow-up grids (week16_central_lr_seeds: the ten central v1 configurations;
week17_slicecap_lr_all_seeds: the eight noisy Step 7.4 arms), balanced accuracy from predictions.csv on
  v1_clean  the v1 clean set (results/ncc/contaminated_test_ids.txt removed, 747 images)
  clean_L4  no match up to L4 with another split at the per-image thresholds (D80, results/screen/recal_img)
  primary   clean_L4 without Figshare images whose id stem crosses splits (D81)
Seed means with t-based 95% intervals, with the v1 runs at lr 0.02 beside the central configurations, and the
per-run record epsilon and, for record-level runs on the k_max data, the per-patient epsilon stored by run.py.
Runs that are missing are counted and left out.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.class_sensitivity import PROB, t_ci  # noqa: E402
from scripts.run_grid import expand  # noqa: E402
from src.run import deep_update, resolve, run_id  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRIDS = ("week16_central_lr_seeds", "week17_slicecap_lr_all_seeds")


def bal_acc(pred: pd.DataFrame, ids: set) -> float:
    p = pred[pred.image_id.isin(ids)]
    y, q = p.y.values, p[PROB].values.argmax(1)
    return float(np.mean([(q[y == c] == c).mean() for c in range(len(PROB)) if (y == c).any()]))


def arm(c: dict) -> str:
    d = c["dp"]
    trim = " (k_max 32 data)" if c["data"].get("train_drop") else ""
    if not d["enabled"]:
        return "no DP" + trim
    unit = "patient sampling" if d.get("unit") == "unit" else (
        f"slice cap m {d['slice_cap']}" if d.get("slice_cap") else "record level")
    if d.get("noise_multiplier") == 0:
        return f"{unit}, clip only{trim}"
    if d.get("target_epsilon") is not None:
        return f"{unit}, eps {d['target_epsilon']:g}{trim}"
    return f"{unit}, sigma {d['noise_multiplier']:.4f}{trim}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--grids-dir", default=os.path.join(ROOT, "configs", "grids"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tables", "week18_tuned"))
    a = ap.parse_args(argv)
    con = pd.read_csv(os.path.join(a.results, "screen", "recal_img", "contamination.csv"))
    te = con[con.split == "test"]
    v1 = set(open(os.path.join(a.results, "ncc", "contaminated_test_ids.txt")).read().splitlines()) - {""}
    sets = {"v1_clean": set(te.image_id) - v1, "clean_L4": set(te.image_id[te.level == "none"]),
            "primary": set(te.image_id[(te.level == "none") & ~te.stem_crosses_splits.astype(bool)])}
    recs, missing = [], 0
    for g in GRIDS:
        path = os.path.join(a.grids_dir, f"{g}.yaml")
        if not os.path.exists(path):
            continue
        for c in expand(yaml.safe_load(open(path))):
            c = resolve(c)
            variants = [("selected", c)]
            if g == GRIDS[0] and c["optim"]["lr"] != 0.02:                # the v1 run at lr 0.02, same seed
                variants.append(("v1 lr 0.02", resolve(deep_update(c, {"optim": {"lr": 0.02}}))))
            for which, cc in variants:
                rid = run_id(cc)
                f = os.path.join(a.results, "runs", rid, "predictions.csv")
                if not os.path.exists(f):
                    missing += 1
                    continue
                pred = pd.read_csv(f)
                pv = json.load(open(os.path.join(a.results, "runs", rid, "metrics.json"))).get("privacy", {})
                recs.append({"grid": g, "arm": arm(cc), "which": which, "lr": cc["optim"]["lr"],
                             "seed": cc["train"]["seed"], "run_id": rid, "epsilon": pv.get("epsilon"),
                             "patient_epsilon_worst": pv.get("patient_epsilon_worst"),
                             **{k: bal_acc(pred, s) for k, s in sets.items()}})
    df = pd.DataFrame(recs).drop_duplicates(["run_id", "which"])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out + "_per_run.csv", index=False)
    rows = []
    for (g, arm_, which, lr), h in df.groupby(["grid", "arm", "which", "lr"], sort=False):
        r = {"grid": g, "arm": arm_, "which": which, "lr": lr, "n_seeds": len(h),
             "patient_epsilon_worst": h.patient_epsilon_worst.dropna().max() if h.patient_epsilon_worst.notna().any()
             else np.nan}
        for k in sets:
            r[k], r[k + "_lo"], r[k + "_hi"] = t_ci(h[k].values) if len(h) > 1 else (h[k].mean(), np.nan, np.nan)
        rows.append(r)
    s = pd.DataFrame(rows)
    s.to_csv(a.out + ".csv", index=False)
    cols = list(sets)
    lines = ["| Arm | Runs | lr | n | " + " | ".join(f"{c} ({len(sets[c])})" for c in cols) + " |",
             "|---|---|---|---|" + "---|" * len(cols)]
    lines += [f"| {r.arm} | {r.which} | {r.lr:g} | {r.n_seeds} | " +
              " | ".join(f"{r[c]:.3f} ({r[c + '_lo']:.3f} to {r[c + '_hi']:.3f})" for c in cols) + " |"
              for _, r in s.iterrows()]
    md = "\n".join(lines) + (f"\n\nBalanced accuracy, seeds 1 to 5, mean with 95% t-interval; test images per set in "
                             f"brackets. Learning rate selected by the lowest best validation loss at seed 0 among "
                             f"0.02, 0.01, 0.003 and 0.001. Runs missing: {missing}.\n")
    open(a.out + ".md", "w").write(md)
    print(md)
    return s


if __name__ == "__main__":
    main()
