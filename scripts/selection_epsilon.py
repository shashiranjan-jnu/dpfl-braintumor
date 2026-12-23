"""Privacy cost of choosing the learning rate on private validation data (D91). CPU only, a few minutes.

    python scripts/selection_epsilon.py --out results/tables/week22_selection_eps

Every noisy configuration of the tuned grids picked its learning rate from four candidates (0.02, 0.01, 0.003,
0.001) by the lowest best validation loss of a seed-0 run (D75, D77), and the reported models are new runs at seeds
1 to 5 with the chosen rate. All five runs used the same private training records, so the procedure that releases
one reported model is, by sequential composition, at most as private as five runs of the mechanism: the four
selection runs (the choice is post-processing of them) and the released run. Following D34 (Kaissis et al., 2021;
Papernot and Steinke, 2022) the table states, for each configuration,

  eps_1    one run, as stated in the paper (must reproduce the stored epsilon, checked)
  eps_k4   the four candidate runs composed (the bound D34 would give if the selected seed-0 run were released)
  eps_k5   the whole procedure, four selection runs and the released run composed (the bound the paper reports)

Composition of n runs is computed exactly as n x 1000 steps of the same subsampled Gaussian mechanism:
  stated epsilon      with the run's own accountant (Opacus RDP for every tuned run), per record or per unit
  per-patient epsilon with src/privacy/patient_accounting.py (PLD, RDP fallback), for the worst patient: one unit for
                      patient sampling, the k_max = 32 slice patient for slice-cap and record-level arms on the k_max
                      data. Left empty for record-level arms on the full v1 data, whose per-patient bound is the
                      group bound of D81 (results/tables/week17_stem_eps).
Clip-only and no-DP configurations have no finite epsilon and are left out. The bound is not tight: random-stopping
selection (Papernot and Steinke, 2022) would give less, but it was not the procedure run.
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
from src.privacy import dp as dpm  # noqa: E402
from src.privacy import patient_accounting as pa  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SELECTIONS = {"week16_central_lr_selection": "full v1 data", "week17_slicecap_lr_all_selection": "k_max 32 data"}
NS = (1, 4, 5)


def arm_name(dp: dict) -> str:
    unit = ("patient sampling" if dp.get("unit") == "unit"
            else f"slice cap m {dp['slice_cap']}" if dp.get("slice_cap") else "record level")
    if dp.get("target_epsilon") is not None:
        return f"{unit}, eps {dp['target_epsilon']:g}"
    return f"{unit}, sigma {dp['noise_multiplier']:.4f}"


def config_key(cfg: dict) -> str:
    c = json.loads(json.dumps(cfg))
    c["optim"].pop("lr", None)
    c.get("train", {}).pop("seed", None)
    return json.dumps(c, sort_keys=True)


def rows_for(results: str, table: str, data: str) -> list[dict]:
    sel = pd.read_csv(os.path.join(results, "tables", f"{table}.csv"))
    groups: dict[str, list] = {}
    for _, r in sel.iterrows():
        cfg = yaml.safe_load(open(os.path.join(results, "runs", r.run_id, "config.yaml")))
        groups.setdefault(config_key(cfg), []).append((r, cfg))
    out = []
    for members in groups.values():
        chosen = [(r, c) for r, c in members if bool(r.selected)]
        assert len(chosen) == 1, f"{table}: {len(chosen)} selected runs in one configuration"
        r, cfg = chosen[0]
        pv = json.load(open(os.path.join(results, "runs", r.run_id, "metrics.json")))["privacy"]
        sigma = float(pv.get("sigma") or 0.0)
        if not pv.get("enabled") or sigma <= 0:
            continue
        q, steps, delta, acc = float(pv["q"]), int(pv["steps"]), float(pv["delta"]), cfg["dp"]["accountant"]
        unit = pv.get("unit") == "unit"
        cap = pv.get("slice_cap")
        kmax = pv.get("k_max_present")
        row = {"data": data, "arm": arm_name(cfg["dp"]), "n_candidates": len(members), "lr_selected": r.lr,
               "selected_run": r.run_id, "sigma": sigma, "accountant": acc,
               "unit_of_stated_eps": "patient (unit)" if unit else "record (image)"}
        for n in NS:
            row[f"eps_{n}"] = dpm.epsilon_opacus(sigma, q, steps * n, delta, acc)
            if unit:
                pe, how = pa.epsilon(sigma, [1], None, q, steps * n, delta)
            elif kmax is not None:
                pe, how = pa.epsilon(sigma, [int(kmax)], None if cap is None else int(cap), q, steps * n, delta)
            else:
                pe, how = np.nan, ""
            row[f"patient_eps_{n}"], row["patient_eps_method"] = pe, how
        stored = float(pv["epsilon"])
        assert abs(row["eps_1"] - stored) < 1e-6 * max(1.0, stored), (r.run_id, row["eps_1"], stored)
        if pv.get("patient_epsilon_worst") is not None:
            s = float(pv["patient_epsilon_worst"])
            assert abs(row["patient_eps_1"] - s) < 1e-3 * max(1.0, s), (r.run_id, row["patient_eps_1"], s)
        out.append(row)
    return out


def federated(results: str, out: str):
    """Federated FedAvg on the natural partition (D167): two candidate rates at seed 0 and the released run, composed as
    three runs, in the same way as the five runs of the central configurations."""
    d = pd.read_csv(os.path.join(results, "tables", "week23_primary_per_run.csv"))
    d = d[(d["cfg.fl.mode"] == "federated") & (d["cfg.fl.algorithm"] == "fedavg") & (d["cfg.data.scenario"] == "natural3")
          & d["cfg.dp.enabled"].astype(bool) & (d["cfg.dp.unit"] != "unit") & d["cfg.fl.weight_noise"].isna()]
    rows = []
    for eps, g in d.groupby("cfg.dp.target_epsilon"):
        r = g.iloc[0]
        e = {n: dpm.epsilon_opacus(float(r.sigma), float(r["cfg.dp.sample_rate"]), int(r.steps) * n,
                                   float(r["cfg.dp.delta"]), r["cfg.dp.accountant"]) for n in (1, 2, 3)}
        assert abs(e[1] - float(r.epsilon)) < 1e-6 * max(1.0, float(r.epsilon)), (eps, e[1], r.epsilon)
        rows.append({"target_epsilon": eps, "sigma": r.sigma, "n_candidates": 2, "eps_1": e[1], "eps_2": e[2],
                     "eps_3": e[3], "factor": e[3] / e[1]})
    f = pd.DataFrame(rows)
    f.to_csv(out + ".csv", index=False)
    print(f.to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--federated", action="store_true", help="only the federated selection cost, week29_selection_eps_fed")
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tables", "week22_selection_eps"))
    a = ap.parse_args(argv)
    if a.federated:
        return federated(a.results, os.path.join(a.results, "tables", "week29_selection_eps_fed"))
    rows = []
    for table, data in SELECTIONS.items():
        if os.path.exists(os.path.join(a.results, "tables", f"{table}.csv")):
            rows += rows_for(a.results, table, data)
    d = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    d.to_csv(a.out + ".csv", index=False)
    f = lambda v: "" if not np.isfinite(v) else f"{v:.2f}"  # noqa: E731
    lines = ["# Privacy cost of learning-rate selection (D91)", "",
             "One run (as stated), the four candidate runs composed, and the whole procedure (four selection runs "
             "and the released run). Stated epsilon with the run's accountant; per-patient epsilon (PLD) for the "
             "worst patient where defined. delta = 1e-5.", "",
             "| Data | Configuration | Selected lr | eps, 1 run | eps, 4 runs | eps, 5 runs | per-patient, 1 run | "
             "per-patient, 4 runs | per-patient, 5 runs |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in d.iterrows():
        lines.append(f"| {r.data} | {r.arm} | {r.lr_selected:g} | {f(r.eps_1)} | {f(r.eps_4)} | {f(r.eps_5)} | "
                     f"{f(r.patient_eps_1)} | {f(r.patient_eps_4)} | {f(r.patient_eps_5)} |")
    open(a.out + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
