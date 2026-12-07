"""Step 7.6 one-run canary audit (D85). CPU only.

    python scripts/canary_audit.py --grid configs/grids/week19_canary.yaml --runs results/runs \
        --out results/tables/week19_canary

Every target run trained with 100 synthetic canary patients (4 slices, random label), each included with
probability 1/2 from its own draw (src/data/data.py add_canaries). A canary patient's score is the mean over its
slices of minus the cross-entropy loss of its label under the released model. Following the one-run audit of
Steinke, Nasr and Jagielski (2023) [CHECK: verify the reference before citing], the auditor guesses "included" for
the k highest scores and "excluded" for the k lowest (k = 10, fixed before any run) and abstains on the rest.
Under epsilon-DP for one canary patient, the number of correct guesses among r is stochastically dominated by
Binomial(r, e^eps / (1 + e^eps)); the 95% lower bound is the largest eps whose tail probability at the observed
count is at most 0.05. The delta term (delta = 1e-5 per patient) is neglected [CHECK]. Runs of one configuration are
independent trainings, so their guesses are pooled (r = 2 k per run). Reported beside it: the AUC of the scores
(included against excluded), and the bound at k = 5 and 20 as a sensitivity. With r = 100 pooled guesses the largest
bound the audit can return is about 3.5, so a bound near zero is "consistent with" the accounted epsilon and never
"validates" it (protocol_v2.yaml).
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.run_grid import expand  # noqa: E402
from src.run import resolve, run_id  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K_MAIN = 10


def lower_bound(correct: int, r: int, alpha: float = 0.05) -> float:
    """Largest eps with P[Binomial(r, e^eps/(1+e^eps)) >= correct] <= alpha (0 if none)."""
    if r == 0 or stats.binom.sf(correct - 1, r, 0.5) > alpha:
        return 0.0
    lo, hi = 0.0, 50.0
    for _ in range(100):
        mid = (lo + hi) / 2
        p = math.exp(mid) / (1 + math.exp(mid))
        if stats.binom.sf(correct - 1, r, p) <= alpha:
            lo = mid
        else:
            hi = mid
    return lo


def guesses(score: np.ndarray, inc: np.ndarray, k: int) -> tuple[int, int]:
    order = np.argsort(-score, kind="stable")
    top, bottom = order[:k], order[len(order) - k:]
    return int(inc[top].sum() + (~inc[bottom]).sum()), 2 * k


def label(c: dict) -> str:
    d = c["dp"]
    head = "FedAvg natural3" if c["fl"]["mode"] == "federated" else "Central"
    if c["fl"].get("weight_noise"):
        return f"{head}, weight noise {c['fl']['weight_noise']:g}"
    if not d["enabled"]:
        return f"{head}, no DP"
    unit = "patient" if d.get("unit") == "unit" else "record"
    return f"{head}, {unit} eps {d.get('target_epsilon'):g}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default=os.path.join(ROOT, "configs", "grids", "week19_canary.yaml"))
    ap.add_argument("--runs", default=os.path.join(ROOT, "results", "runs"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tables", "week19_canary_audit"))
    a = ap.parse_args(argv)
    recs = []
    for c in expand(yaml.safe_load(open(a.grid))):
        c = resolve(c)
        rid = run_id(c)
        f = os.path.join(a.runs, rid, "canaries.csv")
        if not os.path.exists(f):
            print("missing", rid)
            continue
        t = pd.read_csv(f)
        g = t.groupby("canary").agg(score=("loss", lambda v: -v.mean()), included=("included", "first"))
        s, inc = g.score.values, g.included.values.astype(bool)
        rec = {"config": label(c), "seed": c["train"]["seed"], "run_id": rid, "n": len(g), "n_in": int(inc.sum()),
               "auc": float(roc_auc_score(inc, s)) if 0 < inc.sum() < len(inc) else np.nan}
        for k in (5, K_MAIN, 20):
            rec[f"correct_k{k}"], rec[f"r_k{k}"] = guesses(s, inc, k)
            rec[f"eps_lb_k{k}"] = lower_bound(rec[f"correct_k{k}"], rec[f"r_k{k}"])
        recs.append(rec)
    df = pd.DataFrame(recs)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out + "_per_run.csv", index=False)
    rows = []
    for cfg, g in df.groupby("config", sort=False):
        r = {"config": cfg, "n_runs": len(g), "auc_mean": g.auc.mean(), "auc_min": g.auc.min(), "auc_max": g.auc.max()}
        for k in (5, K_MAIN, 20):
            cc, rr = int(g[f"correct_k{k}"].sum()), int(g[f"r_k{k}"].sum())
            r[f"correct_k{k}"], r[f"r_k{k}"], r[f"eps_lb_k{k}"] = cc, rr, lower_bound(cc, rr)
        rows.append(r)
    s = pd.DataFrame(rows)
    s.to_csv(a.out + ".csv", index=False)
    lines = ["| Configuration | Runs | AUC mean (range) | Correct / guesses (k = 10) | 95% lower bound on eps | "
             "Bound at k = 5 | Bound at k = 20 |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r.config} | {r.n_runs} | {r.auc_mean:.3f} ({r.auc_min:.3f} to {r.auc_max:.3f}) | "
              f"{r.correct_k10} / {r.r_k10} | {r.eps_lb_k10:.2f} | {r.eps_lb_k5:.2f} | {r.eps_lb_k20:.2f} |"
              for _, r in s.iterrows()]
    md = "\n".join(lines) + ("\n\nOne-run audit with 100 synthetic canary patients per run (4 slices, random label, "
                             "inclusion probability 1/2), guesses pooled over the runs of a configuration. The bound "
                             "for k = 10 was fixed before any run; k = 5 and 20 are a sensitivity. Delta neglected.\n")
    open(a.out + ".md", "w").write(md)
    print(md)
    return s


if __name__ == "__main__":
    main()
