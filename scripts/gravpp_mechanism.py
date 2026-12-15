"""Grav++ under client-side DP: does the pull collapse to client size cubed? (D118, D119)

Under client-side DP-SGD the norm of a client update is dominated by the calibrated noise,
whose norm scales as 1/(q n_k). The Grav++ pull n_k rho_k^gamma / r_k^2 then behaves as
n_k^3 while reputations are close. For every Grav++ run this script reports, from the
per-round weights logged in metrics.json and the client sizes in log.txt:

  w1_vs_n3_maxdiff   largest |round-1 weight - n_k^3 share| over clients
  w_largest_mean     mean weight of the largest client over rounds (FedAvg: n_max / N)
  sum_w2_mean        mean over rounds of sum_k w_k^2 (FedAvg: sum_k (n_k/N)^2)
  noise_var_ratio    mean over rounds of sum_k w_k^2 / n_k^2 divided by the FedAvg value,
                     the DP-noise variance of the aggregate relative to FedAvg (DP runs only)
  zero_recall        classes with test sensitivity 0 at the selected round

    python scripts/gravpp_mechanism.py [--runs results/runs] [--out results/tables/week27_gravpp_mechanism] [--seeds 1,2,3,4,5]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd
import yaml

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]


def sizes_from_log(path: str) -> np.ndarray | None:
    with open(path) as f:
        for line in f:
            m = re.search(r"clients \[([0-9, ]+)\]", line)
            if m:
                return np.array([float(x) for x in m.group(1).split(",")])
    return None


def summarise(run_dir: str) -> dict | None:
    cfg = yaml.safe_load(open(os.path.join(run_dir, "config.yaml")))
    if cfg["fl"].get("algorithm") != "gravpp" or not os.path.exists(os.path.join(run_dir, "metrics.json")):
        return None
    m = json.load(open(os.path.join(run_dir, "metrics.json")))
    n = sizes_from_log(os.path.join(run_dir, "log.txt"))
    W = np.array([h["grav_weights"] for h in m["history"] if h.get("grav_weights") is not None])
    if n is None or W.size == 0 or W.shape[1] != len(n):
        return None
    fa = n / n.sum()
    n3 = n ** 3 / (n ** 3).sum()
    big = int(np.argmax(n))
    dp = bool(m["privacy"].get("enabled"))
    t = m["test_best"]
    row = {
        "run_id": m["run_id"], "scenario": cfg["data"]["scenario"],
        "epsilon": round(m["privacy"]["epsilon"], 3) if dp else None, "lr": cfg["optim"]["lr"],
        "seed": cfg["train"]["seed"], "K": len(n),
        "n_largest_share": fa[big], "n3_largest_share": n3[big],
        "w1_largest": W[0, big], "w1_vs_n3_maxdiff": float(np.abs(W[0] - n3).max()),
        "w_largest_mean": float(W[:, big].mean()),
        "largest_is_top_frac": float((W.argmax(1) == big).mean()),
        "sum_w2_mean": float((W ** 2).sum(1).mean()), "sum_w2_fedavg": float((fa ** 2).sum()),
        "noise_var_ratio": float(((W ** 2) / n ** 2).sum(1).mean() / ((fa ** 2) / n ** 2).sum()) if dp else None,
        "bal_acc_clean": t["balanced_accuracy"],
        "zero_recall": ",".join(c for c in CLASSES if t.get(f"sens_{c}", 1.0) == 0.0) or "-",
    }
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs")
    ap.add_argument("--out", default="results/tables/week27_gravpp_mechanism")
    ap.add_argument("--seeds", default="1,2,3,4,5", help="seeds to include; the seed-0 pilot (D118) is left out")
    a = ap.parse_args()
    rows = [r for d in sorted(glob.glob(os.path.join(a.runs, "*"))) if os.path.isdir(d) for r in [summarise(d)] if r]
    d = pd.DataFrame(rows)
    if not d.empty:
        d = d[d["seed"].isin([int(x) for x in a.seeds.split(",")])]
    if d.empty:
        print("no Grav++ runs found")
        return
    d["regime"] = d["epsilon"].map(lambda e: "no DP" if pd.isna(e) else f"eps {e:.0f}")
    d = d.sort_values(["scenario", "regime", "seed", "lr"])
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    d.to_csv(a.out + ".csv", index=False)
    g = d.groupby(["scenario", "regime"]).agg(
        runs=("run_id", "size"), n_largest_share=("n_largest_share", "first"), n3_largest_share=("n3_largest_share", "first"),
        w_largest_mean=("w_largest_mean", "mean"), w1_vs_n3_maxdiff=("w1_vs_n3_maxdiff", "max"),
        sum_w2_mean=("sum_w2_mean", "mean"), sum_w2_fedavg=("sum_w2_fedavg", "first"),
        noise_var_ratio=("noise_var_ratio", "mean"),
        runs_with_zero_recall=("zero_recall", lambda s: int((s != "-").sum()))).reset_index()
    head = ("# Grav++ weights against client size (D118, D119)\n\nPer configuration over seeds. Under DP the round-1 "
            "weights are compared with the n_k^3 shares; noise_var_ratio is the DP-noise variance of the aggregate "
            "relative to FedAvg weights.\n\n")
    try:
        body = g.to_markdown(index=False, floatfmt=".3f")
    except ImportError:
        body = g.to_string(index=False, float_format=lambda x: f"{x:.3f}")
    open(a.out + ".md", "w").write(head + body + "\n")
    print(g.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
