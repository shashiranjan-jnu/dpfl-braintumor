"""Grav++ against FedAvg and SCAFFOLD on the primary test set (D119, Step 9.3). CPU only, a few minutes.

    python scripts/gravpp_primary.py [--results results] [--out results/tables/week27_gravpp_primary]

Scores every run of week27_gravpp_seeds_a and _b (seeds 1-5) on the 602-image primary set and on the 747-image clean
set, with the same test-set definitions and metrics as primary_rescore.py. FedAvg and size-weighted SCAFFOLD come from
the frozen per-run table week23_primary_per_run.csv, so the comparison uses exactly the runs reported in the paper.
Pairs are formed by seed within (partition, regime, learning rate); the test is a paired t-test over seeds with Holm
correction over the 15 configurations, as in the SCAFFOLD comparison (primary_rescore.scaffold).

  <out>_per_run.csv   every Grav++ run: clean and primary balanced accuracy, per-class sensitivity, tumour missed
  <out>.csv / .md     per configuration: FedAvg, SCAFFOLD and Grav++ primary means with t-based 95% intervals,
                      Grav++ minus FedAvg (paired, Holm) on primary and clean, runs with a class at zero recall, and
                      the largest client's share under FedAvg weights (n / N) and under n^3 weights
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from scripts.class_sensitivity import CLASSES  # noqa: E402
from scripts.gravpp_mechanism import sizes_from_log  # noqa: E402
from scripts.primary_rescore import holm, metrics, t_ci, test_sets  # noqa: E402
from scripts.run_grid import expand  # noqa: E402
from scripts.summarise import regime  # noqa: E402
from src.run import resolve, run_id  # noqa: E402

GRIDS = ["week27_gravpp_seeds_a", "week27_gravpp_seeds_b"]
SCEN = ["natural3", "iid_k10", "dir0.1_k10", "dir0.5_k10", "dir5.0_k10"]
REG = ["no DP", "eps 8", "eps 3"]


def gravpp_runs(results: str, clean: set, primary: set) -> pd.DataFrame:
    recs = []
    for g in GRIDS:
        for c in expand(yaml.safe_load(open(os.path.join(ROOT, "configs", "grids", f"{g}.yaml")))):
            c = resolve(c)
            rid = run_id(c)
            rdir = os.path.join(results, "runs", rid)
            m = json.load(open(os.path.join(rdir, "metrics.json")))
            pred = pd.read_csv(os.path.join(rdir, "predictions.csv"))
            cl, pr = metrics(pred, clean), metrics(pred, primary)
            # the stored metric (full 813-image test set) must be reproduced before the subset values are trusted
            full = metrics(pred, set(pred.image_id))["bal_acc"]
            assert abs(full - m["test_best"]["balanced_accuracy"]) < 1e-6, (rid, full, m["test_best"]["balanced_accuracy"])
            n = sizes_from_log(os.path.join(rdir, "log.txt"))
            r = {"run_id": rid, "grid": g, "cfg.data.scenario": c["data"]["scenario"],
                 "cfg.dp.enabled": c["dp"]["enabled"], "cfg.dp.target_epsilon": c["dp"]["target_epsilon"],
                 "cfg.dp.unit": c["dp"].get("unit"), "cfg.dp.noise_multiplier": c["dp"].get("noise_multiplier"),
                 "cfg.fl.weight_noise": c["fl"].get("weight_noise"), "cfg.optim.lr": c["optim"]["lr"],
                 "cfg.train.seed": c["train"]["seed"], "epsilon": m["privacy"]["epsilon"],
                 "best_round": m["best_round"], "diverged": m.get("diverged", False),
                 "test.balanced_accuracy": m["test_best"]["balanced_accuracy"],
                 "clean.bal_acc": cl["bal_acc"], **{f"primary.{k}": v for k, v in pr.items()},
                 "n_largest_share": float(n.max() / n.sum()), "n3_largest_share": float(n.max() ** 3 / (n ** 3).sum())}
            recs.append(r)
    d = pd.DataFrame(recs)
    d["regime"] = d.apply(regime, axis=1)
    d["zero_recall"] = d.apply(lambda r: ",".join(c for c in CLASSES if r[f"primary.sens_{c}"] == 0.0) or "-", axis=1)
    return d


def compare(gp: pd.DataFrame, frozen: pd.DataFrame) -> pd.DataFrame:
    f = frozen[(frozen["cfg.fl.mode"] == "federated") & (frozen["cfg.train.seed"] >= 1)
               & frozen["cfg.fl.local_client"].isna()]
    rows = []
    for scen in SCEN:
        for reg in REG:
            g = gp[(gp["cfg.data.scenario"] == scen) & (gp.regime == reg)]
            lr = float(g["cfg.optim.lr"].iloc[0])
            sel = (f["cfg.data.scenario"] == scen) & (f.regime == reg) & (f["cfg.optim.lr"] == lr)
            fa, sc = f[sel & (f["cfg.fl.algorithm"] == "fedavg")], f[sel & (f["cfg.fl.algorithm"] == "scaffold")]
            pair = g.merge(fa, on="cfg.train.seed", suffixes=("_g", "_f"))
            assert len(pair) == 5 and pair["cfg.train.seed"].is_unique, (scen, reg, len(pair))
            r = {"partition": scen, "regime": reg, "lr": lr, "n_pairs": len(pair),
                 "n_largest_share": g.n_largest_share.iloc[0], "n3_largest_share": g.n3_largest_share.iloc[0]}
            for name, v in (("fedavg", fa["primary.bal_acc"]), ("scaffold", sc["primary.bal_acc"]),
                            ("gravpp", g["primary.bal_acc"])):
                r[name], r[name + "_lo"], r[name + "_hi"] = t_ci(v.values)
                r[name + "_sd"] = float(np.std(v.values, ddof=1)) if len(v) > 1 else np.nan
            for col, name in (("primary.bal_acc", "primary"), ("clean.bal_acc", "clean")):
                a, b = pair[col + "_f"].values, pair[col + "_g"].values
                r[f"{name}_diff"], r[f"{name}_p"] = float((b - a).mean()), float(stats.ttest_rel(b, a).pvalue)
            r["gravpp_runs_zero_recall"] = int((g.zero_recall != "-").sum())
            rows.append(r)
    d = pd.DataFrame(rows)
    for name in ("primary", "clean"):
        d[f"{name}_p_holm"] = holm(d[f"{name}_p"].values)
    return d


def markdown(d: pd.DataFrame) -> str:
    L = ["# Grav++ against FedAvg and SCAFFOLD, primary test set (D119)", "",
         "Seeds 1-5 at the FedAvg-selected learning rate. Means of primary balanced accuracy with t-based 95% intervals; "
         "difference = Grav++ minus FedAvg, paired over seeds, Holm over the 15 configurations. Largest share: weight of "
         "the largest client under FedAvg (n / N) and under n^3 weights.", "",
         "| Partition | Regime | lr | Largest n/N | Largest n^3 | FedAvg | SCAFFOLD | Grav++ | Diff (Holm p) | Zero-recall runs |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    ci = lambda r, k: f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]"  # noqa: E731
    for _, r in d.iterrows():
        L.append(f"| {r.partition} | {r.regime} | {r.lr:g} | {r.n_largest_share:.3f} | {r.n3_largest_share:.3f} | "
                 f"{ci(r, 'fedavg')} | {ci(r, 'scaffold')} | {ci(r, 'gravpp')} | "
                 f"{r.primary_diff:+.3f} ({r.primary_p_holm:.3f}) | {r.gravpp_runs_zero_recall}/5 |")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tables", "week27_gravpp_primary"))
    a = ap.parse_args(argv)
    clean, primary = test_sets(a.results)
    gp = gravpp_runs(a.results, clean, primary)
    frozen = pd.read_csv(os.path.join(a.results, "tables", "week23_primary_per_run.csv"))
    d = compare(gp, frozen)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    gp.to_csv(a.out + "_per_run.csv", index=False)
    d.to_csv(a.out + ".csv", index=False)
    open(a.out + ".md", "w").write(markdown(d))
    print(markdown(d))


if __name__ == "__main__":
    main()
