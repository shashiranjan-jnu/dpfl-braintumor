"""Step 7.3: the patient attack on graph units, from stored LiRA scores (D79). CPU only.

    python scripts/mia_units.py --results results --units results/units/units.csv \
        --out results/tables/week17_mia_units

Reuses the LiRA fit of scripts/mia_tables.py (same shadows, statistic and scores) for natural3 FedAvg at no DP,
epsilon 8, 3 and 1 and the weight-noise comparators, seeds 1 to 5. A unit is a member when all its images are in the
training split and a non-member when all are in the test split; units that cross splits or include validation images
are left out. Unit scores sum (online) or average (offline) the image scores, as in v1. Four unit definitions:
  v1_figshare  v1 units of Figshare patients (reproduces online_patient_auc of week07_lira)
  graph        graph units of Step 7.3, all sources
  graph_fig    graph units that contain a Figshare image
  stem         graph units with Figshare id stems merged (sensitivity, D78); stem_fig those with a Figshare image
Reports AUC and TPR at 10% FPR per unit definition, seed means with t-based 95% intervals, and the unit counts.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts import make_shadow_grid as msg  # noqa: E402
from scripts.mia_tables import label, lira_fit, lira_scores, load_phi, t_ci  # noqa: E402
from scripts.run_grid import expand  # noqa: E402
from src.attacks.mia import attack_summary  # noqa: E402
from src.data.data import shadow_members  # noqa: E402
from src.run import deep_update, resolve, run_id  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def unit_sets(unit: np.ndarray, split: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Units (among rows with keep) entirely in train (members) and entirely in test (non-members)."""
    df = pd.DataFrame({"u": unit, "s": split})
    sets = df.groupby("u").s.agg(lambda s: frozenset(s))
    us = np.unique(unit[keep])
    mem = np.array([u for u in us if sets[u] == frozenset({"train"})])
    non = np.array([u for u in us if sets[u] == frozenset({"test"})])
    return mem, non


def unit_scores(scores: np.ndarray, unit: np.ndarray, valid: np.ndarray, us: np.ndarray, agg) -> np.ndarray:
    out = []
    for u in us:
        r = np.flatnonzero((unit == u) & valid)
        if len(r):
            out.append(agg(scores[r]))
    return np.array(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--splits", default=os.path.join(ROOT, "data_manifest", "splits_v1.csv"))
    ap.add_argument("--units", default=os.path.join(ROOT, "results", "units", "units.csv"))
    ap.add_argument("--grids-dir", default=os.path.join(ROOT, "configs", "grids"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tables", "week17_mia_units"))
    a = ap.parse_args(argv)
    sp = pd.read_csv(a.splits)
    un = pd.read_csv(a.units)
    if not (un.image_id.values == sp.image_id.values).all():
        raise ValueError("units.csv is not aligned with the splits file")
    y = sp.label_id.values.astype(int)
    split, src = sp.split.values, sp.source.values
    fig = src == "figshare"
    fig_graph = pd.Series(fig).groupby(un.unit_graph.values).transform("any").values
    defs = {"v1_figshare": (sp.unit.values, fig), "graph": (un.unit_graph.values, np.ones(len(sp), bool)),
            "graph_fig": (un.unit_graph.values, fig_graph), "stem": (un.unit_stem.values, np.ones(len(sp), bool)),
            "stem_fig": (un.unit_stem.values, pd.Series(fig).groupby(un.unit_stem.values).transform("any").values)}
    sets = {k: unit_sets(u, split, keep) for k, (u, keep) in defs.items()}

    targets = list(msg.LIRA_TARGETS)
    wn = os.path.join(a.grids_dir, "week07_wn_seeds.yaml")
    if os.path.exists(wn):
        targets += yaml.safe_load(open(wn))["presets"]
    recs = []
    for t in targets:
        sh_phi, sh_in = [], []
        for c in expand(msg.shadow_grid("x", msg.shadow_presets([t], a.results), "")):
            p = load_phi(a.results, run_id(resolve(c)), y)
            if p is not None:
                sh_phi.append(p)
                sh_in.append(shadow_members(sp, c["data"]["shadow"]["seed"], c["data"]["shadow"]["frac"]))
        lab = label(resolve(t))
        if len(sh_phi) < 4:
            print(f"{lab}: only {len(sh_phi)} shadows, skipped")
            continue
        fit = lira_fit(np.stack(sh_phi), np.stack(sh_in))
        for seed in (1, 2, 3, 4, 5):
            rid = run_id(resolve(deep_update(t, {"train": {"seed": seed}})))
            tp = load_phi(a.results, rid, y)
            if tp is None:
                continue
            on, off, valid = lira_scores(tp, fit)
            rec = {"regime": lab, "seed": seed, "run_id": rid}
            for k, (u, keep) in defs.items():
                mem, non = sets[k]
                for name, sc, agg in (("online", on, np.sum), ("offline", off, np.mean)):
                    s = attack_summary(unit_scores(sc, u, valid & keep, mem, agg),
                                       unit_scores(sc, u, valid & keep, non, agg))
                    rec[f"{k}_{name}_auc"] = s["auc"]
                    rec[f"{k}_{name}_tpr_at_fpr_0.1"] = s["tpr_at_fpr_0.1"]
                    rec[f"{k}_n_members"], rec[f"{k}_n_nonmembers"] = s["n_members"], s["n_nonmembers"]
            recs.append(rec)
    df = pd.DataFrame(recs)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out + "_per_run.csv", index=False)
    rows = []
    for reg, g in df.groupby("regime", sort=False):
        for k in defs:
            for name in ("online", "offline"):
                for m in ("auc", "tpr_at_fpr_0.1"):
                    mean, lo, hi = t_ci(g[f"{k}_{name}_{m}"].values)
                    rows.append({"regime": reg, "units": k, "attack": name, "metric": m, "n_seeds": len(g),
                                 "mean": mean, "lo": lo, "hi": hi, "members": int(g[f"{k}_n_members"].iloc[0]),
                                 "nonmembers": int(g[f"{k}_n_nonmembers"].iloc[0])})
    s = pd.DataFrame(rows)
    s.to_csv(a.out + ".csv", index=False)
    lines = ["| Regime | Units | Attack | Metric | Mean (95% CI) | Member units | Non-member units |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {r.regime} | {r.units} | {r.attack} | {r.metric} | {r['mean']:.3f} ({r.lo:.3f} to {r.hi:.3f}) | "
              f"{r.members} | {r.nonmembers} |" for _, r in s.iterrows()]
    md = "\n".join(lines) + ("\n\nLiRA unit-level attack, 16 shadow models per target, seeds 1 to 5. Units that cross "
                             "splits or contain validation images are left out. FPR resolution is 1 / non-member "
                             "units.\n")
    open(a.out + ".md", "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
