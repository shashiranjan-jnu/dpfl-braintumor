"""Per-patient epsilon when a patient is a Figshare id stem (D81). CPU only, a few minutes.

    python scripts/stem_accounting.py --out results/tables/week17_stem_eps

D81 makes the id stem the primary patient identity, while every DP run sampled or capped v1 units (one recorded id,
or ids merged by D18). A stem that holds u v1 units with k_1, ..., k_u training slices is therefore protected as
follows, with the accountant of src/privacy/patient_accounting.py (PLD, RDP fallback), q = 0.1, 1000 steps,
delta = 1e-5, worst-case aligned gradients:
  unit-level DP (patient sampling)  u units are sampled independently, each adds at most C, so the stem is a
                                    record of multiplicity u: epsilon(sigma, [u])
  slice cap m (record-level, capped) each unit adds at most min(J_i, m) slices; sum_i min(J_i, m) <=
                                    min(sum_i J_i, m u), so epsilon(sigma, [sum k_i], m u) is an upper bound
  record-level DP                   epsilon(sigma, [sum k_i])
Central training only. The Step 7.4 arms use the k_max = 32 training set (trim list of D69) and the sigmas of
configs/sigma_v2.csv; the v1 unit-level runs use the full training set and the sigmas stored in their tables.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.patient_accounting import DELTA, Q, STEPS  # noqa: E402
from scripts.screen_recalibrate import stems  # noqa: E402
from scripts.units_v2 import DSU  # noqa: E402
from src.privacy import patient_accounting as pa  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def arms(results: str, root: str) -> list[dict]:
    """(name, data, unit or cap, sigma) of every central arm whose guarantee is stated per patient."""
    out = []
    c = pd.read_csv(os.path.join(results, "tables", "week16_central_lr.csv"))
    for e, s in c[(c.privacy_unit == "unit") & np.isfinite(c.epsilon)].groupby("epsilon").sigma.first().items():
        out.append({"arm": f"v1 patient sampling, eps {e:.0f}", "data": "full", "kind": "unit", "m": None, "sigma": s})
    for e, s in c[(c.privacy_unit == "record") & np.isfinite(c.epsilon)].groupby("epsilon").sigma.first().items():
        out.append({"arm": f"v1 record level, eps {e:.0f}", "data": "full", "kind": "record", "m": None, "sigma": s})
    sv = pd.read_csv(os.path.join(root, "configs", "sigma_v2.csv"))
    w = pd.read_csv(os.path.join(results, "tables", "week14_slicecap.csv"))
    for e, s in w[(w.privacy_unit == "unit")].groupby("cfg.dp.target_epsilon").sigma.first().items():
        out.append({"arm": f"7.4 patient sampling, eps_p {e:g}", "data": "kmax32", "kind": "unit", "m": None, "sigma": s})
    for _, r in sv.iterrows():
        m = r["m"] if "m" in sv.columns else r.iloc[1]
        e = r["per_patient_eps"] if "per_patient_eps" in sv.columns else r.iloc[0]
        cap = None if str(m) == "record" else int(m)
        out.append({"arm": f"7.4 {'record level' if cap is None else f'slice cap m {cap}'}, eps_p {float(e):g}",
                    "data": "kmax32", "kind": "record", "m": cap, "sigma": float(r["sigma"])})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--splits", default=os.path.join(ROOT, "data_manifest", "splits_v1.csv"))
    ap.add_argument("--drop", default=os.path.join(ROOT, "data_manifest", "kmax32_dropped_train.csv"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tables", "week17_stem_eps"))
    a = ap.parse_args(argv)
    sp = pd.read_csv(a.splits, dtype={"patient_id": str})
    sp["stem"] = stems(sp.patient_id)
    # a patient is a connected component of v1 units and stems: D18 merged some ids into one v1 unit, and a stem may
    # hold several v1 units, so neither grouping alone covers one person
    tr = sp[(sp.split == "train") & (sp.source == "figshare")].copy()
    d = DSU(len(tr))
    for col in ("unit", "stem"):
        for _, g in pd.Series(np.arange(len(tr))).groupby(tr[col].values):
            for k in g.values[1:]:
                d.union(int(g.values[0]), int(k))
    tr["stem"] = ["P" + str(x) for x in d.labels()]
    drop = set(pd.read_csv(a.drop).image_id)
    data = {"full": tr, "kmax32": tr[~tr.image_id.isin(drop)]}
    rows = []
    cache: dict = {}
    for arm in arms(a.results, ROOT):
        d = data[arm["data"]]
        for st, g in d.groupby("stem"):
            ks = g.groupby("unit").size().tolist()
            u, k = len(ks), int(sum(ks))
            if arm["kind"] == "unit":
                key = ("u", arm["sigma"], u)
                args = (arm["sigma"], [u], None)
            else:
                mm = None if arm["m"] is None else arm["m"] * u
                key = ("r", arm["sigma"], k, mm)
                args = (arm["sigma"], [k], mm)
            if key not in cache:
                cache[key] = pa.epsilon(*args, Q, STEPS, DELTA)
            rows.append({**arm, "stem": st, "n_units": u, "k": k, "max_k_per_unit": max(ks),
                         "eps": cache[key][0], "eps_method": cache[key][1]})
        print(arm["arm"], "done", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out + "_stems.csv", index=False)
    summ = []
    for name, g in df.groupby("arm", sort=False):
        multi = g[g.n_units > 1]
        summ.append({"arm": name, "sigma": g.sigma.iloc[0], "patients": len(g), "patients_with_several_units": len(multi),
                     "max_units": int(g.n_units.max()), "median_eps": g.eps.median(), "max_eps": g.eps.max(),
                     "max_eps_single_unit_stems": g[g.n_units == 1].eps.max(),
                     "max_eps_multi_unit_stems": multi.eps.max() if len(multi) else np.nan,
                     "n_rdp_fallback": int((g.eps_method == "rdp").sum())})
    s = pd.DataFrame(summ)
    s.to_csv(a.out + ".csv", index=False)
    lines = ["| Arm | sigma | Patients | With several units | Max units | Median eps | Max eps (one unit) | "
             "Max eps (several units) |", "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r.arm} | {r.sigma:.4f} | {r.patients} | {r.patients_with_several_units} | {r.max_units} | "
              f"{r.median_eps:.2f} | {r.max_eps_single_unit_stems:.2f} | {r.max_eps_multi_unit_stems:.2f} |"
              for _, r in s.iterrows()]
    md = "\n".join(lines) + ("\n\nFigshare training patients: connected components of v1 units and id stems (D81), central training. Unit-level "
                             "arms: a stem is a record of multiplicity u (its number of v1 units). Slice cap m: upper "
                             "bound with cap m u on the stem's slices. PLD with RDP fallback, q 0.1, 1000 steps, "
                             "delta 1e-5.\n")
    open(a.out + ".md", "w").write(md)
    print(md)
    return s


if __name__ == "__main__":
    main()
