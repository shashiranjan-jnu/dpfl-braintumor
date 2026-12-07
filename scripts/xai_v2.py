"""Step 7.7: explanations under DP against accuracy-matched non-private controls, checkpoint averaging and the
Pareto set (D87). CPU only, reads results/runs/<run_id>/xai_v2.npz, metrics.json and predictions.csv.

    python scripts/xai_v2.py --results results --out results/tables/week20_xai

Images: Figshare test tumour images with expert masks that are in the primary clean set (D81, D82). Metrics: top-15%
IoU of the Grad-CAM map with the mask, and cross-seed consistency (Gupta et al. 2026, scripts/xai_tables.py) over
the first 3 seeds of a configuration, so that DP arms and controls are compared at the same number of models.
Matching target of a DP arm: its mean best-round validation balanced accuracy over seeds (validation, not test).
  early stopping   each of the 3 non-private runs of week20_xai_es contributes the round whose validation
                   balanced accuracy is closest to the target (ties: earliest)
  data fraction    the fraction of week20_xai_frac whose mean best-round validation balanced accuracy is closest
Comparison: per-image difference (DP minus control) averaged over images, 2000 bootstrap resamples of test persons;
90% and 95% intervals; equivalence (TOST) when the 90% interval lies within the margin of protocol_v2.yaml (0.05);
two-sided bootstrap p for a difference, Holm-adjusted within each (metric, control) family. Matching gaps above the
tolerance (0.01) are reported, not hidden. Checkpoint averaging: IoU of Grad-CAM maps averaged over the last 1, 5
and 10 releases against the selected model. Pareto: per-patient epsilon of a single-unit patient (week17_stem_eps),
balanced accuracy on the primary set, IoU and consistency; non-dominated arms within budgets 8, 16 and 32; audited
leakage is listed where an audit exists.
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
from scripts.run_grid import expand  # noqa: E402
from scripts.tuned_summary import bal_acc  # noqa: E402
from src.data.data import person_units  # noqa: E402
from src.run import resolve, run_id  # noqa: E402
from src.xai.metrics import consistency_iou  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROB = ["p_glioma", "p_meningioma", "p_notumor", "p_pituitary"]
N_CONS = 3


def arm_label(c: dict) -> str:
    d = c["dp"]
    if not d["enabled"]:
        return "no DP"
    if c["fl"]["mode"] == "federated":
        return f"FedAvg record eps {d['target_epsilon']:g}"
    if d.get("slice_cap"):
        return f"slice cap m {d['slice_cap']} (per-patient eps 32)"
    unit = "patient" if d.get("unit") == "unit" else "record"
    return f"{unit} eps {d['target_epsilon']:g}"


STEM_ARM = {"record eps 1": "v1 record level, eps 1", "record eps 3": "v1 record level, eps 3",
            "record eps 8": "v1 record level, eps 8", "FedAvg record eps 8": "v1 record level, eps 8",
            "patient eps 16": "v1 patient sampling, eps 16", "patient eps 32": "v1 patient sampling, eps 32",
            "patient eps 64": "v1 patient sampling, eps 64",
            "slice cap m 2 (per-patient eps 32)": "7.4 slice cap m 2, eps_p 32"}


def grid(grids_dir: str, name: str) -> list[dict]:
    return [resolve(c) for c in expand(yaml.safe_load(open(os.path.join(grids_dir, f"{name}.yaml"))))]


def val_curve(results: str, rid: str) -> np.ndarray:
    h = json.load(open(os.path.join(results, "runs", rid, "metrics.json")))["history"]
    return np.array([r.get("val_bal_acc", np.nan) if r.get("val_bal_acc") is not None else np.nan for r in h])


def best_val(results: str, rid: str) -> float:
    m = json.load(open(os.path.join(results, "runs", rid, "metrics.json")))
    return float(val_curve(results, rid)[m["best_round"] - 1])


def boot_diff(d: np.ndarray, groups: np.ndarray, n: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    per = {g: d[groups == g] for g in ug}
    bs = np.array([np.concatenate([per[g] for g in rng.choice(ug, len(ug))]).mean() for _ in range(n)])
    mean = float(d.mean())
    p = float(min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean())))
    return {"diff": mean, "lo90": float(np.quantile(bs, 0.05)), "hi90": float(np.quantile(bs, 0.95)),
            "lo95": float(np.quantile(bs, 0.025)), "hi95": float(np.quantile(bs, 0.975)), "p": p}


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--splits", default=os.path.join(ROOT, "data_manifest", "splits_v1.csv"))
    ap.add_argument("--grids-dir", default=os.path.join(ROOT, "configs", "grids"))
    ap.add_argument("--protocol", default=os.path.join(ROOT, "configs", "protocol_v2.yaml"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tables", "week20_xai"))
    a = ap.parse_args(argv)
    prm = yaml.safe_load(open(a.protocol))["explanations"]
    margin, tol = float(prm["tost_margin"]), float(prm["matching_tolerance"])
    sp = pd.read_csv(a.splits, dtype={"patient_id": str})
    persons = person_units(sp)
    con = pd.read_csv(os.path.join(a.results, "screen", "recal_img", "contamination.csv"))
    prim_mask = (con.split.eq("test") & con.level.eq("none") & ~con.stem_crosses_splits.astype(bool)).values
    prim_ids = set(sp.image_id.values[prim_mask])

    def load(rid):
        f = os.path.join(a.results, "runs", rid, "xai_v2.npz")
        return dict(np.load(f)) if os.path.exists(f) else None

    # ---- DP arms ----
    arms = {}
    for c in grid(a.grids_dir, "week20_xai_dp"):
        rid = run_id(c)
        z = load(rid)
        if z is None:
            print("missing", rid)
            continue
        pr = pd.read_csv(os.path.join(a.results, "runs", rid, "predictions.csv"))
        arms.setdefault(arm_label(c), []).append(
            {"seed": c["train"]["seed"], "rid": rid, "z": z, "val": best_val(a.results, rid),
             "acc": bal_acc(pr, prim_ids)})
    if not arms:
        raise SystemExit("no DP arm with explanation records")
    rows = next(iter(arms.values()))[0]["z"]["rows"]
    sel = prim_mask[rows]
    groups = persons[rows][sel]

    def per_image(zs, key):                      # mean over models, primary images only
        return np.mean([np.asarray(z[key], float)[sel] for z in zs], 0)

    def consistency(cams):                       # list of (n, 8, 8) -> per-image consistency over models
        return consistency_iou(np.stack([np.asarray(c, float)[sel] for c in cams])).mean(0)

    # ---- controls ----
    es = []
    for c in grid(a.grids_dir, "week20_xai_es"):
        rid = run_id(c)
        z = load(rid)
        if z is not None and "iou_rounds" in z:
            es.append({"rid": rid, "z": z, "val": val_curve(a.results, rid)})
    frac = {}
    for c in grid(a.grids_dir, "week20_xai_frac"):
        rid = run_id(c)
        z = load(rid)
        if z is not None:
            frac.setdefault(float(c["data"]["train_fraction"]["frac"]), []).append(
                {"rid": rid, "z": z, "val": best_val(a.results, rid),
                 "acc": bal_acc(pd.read_csv(os.path.join(a.results, "runs", rid, "predictions.csv")), prim_ids)})

    test_rows = es[0]["z"]["test_rows"] if es else None
    test_ids = sp.image_id.values[test_rows] if es else None

    summary, comps = [], []
    for name, runs in arms.items():
        runs = sorted(runs, key=lambda r: r["seed"])
        target = float(np.mean([r["val"] for r in runs]))
        dp_iou = per_image([r["z"] for r in runs], "iou_best")
        dp_cons = consistency([r["z"]["cam8_best"] for r in runs[:N_CONS]])
        row = {"arm": name, "n_seeds": len(runs), "val_bal_acc": target,
               "bal_acc_primary": float(np.mean([r["acc"] for r in runs])),
               "iou_best": float(dp_iou.mean()), "consistency_3": float(dp_cons.mean()),
               "consistency_5": float(consistency([r["z"]["cam8_best"] for r in runs]).mean())}
        for k in (1, 5, 10):
            key = f"iou_avg{k}"
            if all(key in r["z"] for r in runs):
                row[key] = float(per_image([r["z"] for r in runs], key).mean())
        if all("iou_avg10" in r["z"] for r in runs):
            b = boot_diff(per_image([r["z"] for r in runs], "iou_avg10") - dp_iou, groups)
            row.update({"avg10_minus_best": b["diff"], "avg10_minus_best_lo95": b["lo95"],
                        "avg10_minus_best_hi95": b["hi95"]})
        controls = {}
        if es:
            picks = [int(np.nanargmin(np.abs(e["val"] - target))) for e in es]
            iou_c = np.mean([np.asarray(e["z"]["iou_rounds"][r], float)[sel] for e, r in zip(es, picks)], 0)
            cons_c = consistency([e["z"]["cam8_rounds"][r] for e, r in zip(es, picks)])
            accs = []
            for e, r in zip(es, picks):
                pr = pd.DataFrame(np.asarray(e["z"]["test_probs_rounds"][r], float), columns=PROB)
                pr["image_id"], pr["y"] = test_ids, sp.label_id.values[test_rows]
                accs.append(bal_acc(pr, prim_ids))
            gap = float(np.mean([e["val"][r] for e, r in zip(es, picks)]) - target)
            controls["early stopping"] = (iou_c, cons_c, gap, float(np.mean(accs)),
                                          "rounds " + " ".join(str(r + 1) for r in picks))
        if frac:
            means = {f: np.mean([r["val"] for r in v]) for f, v in frac.items()}
            f = min(means, key=lambda k: abs(means[k] - target))
            v = sorted(frac[f], key=lambda r: r["rid"])
            controls["data fraction"] = (per_image([r["z"] for r in v], "iou_best"),
                                         consistency([r["z"]["cam8_best"] for r in v[:N_CONS]]),
                                         float(means[f] - target), float(np.mean([r["acc"] for r in v])),
                                         f"fraction {f:g}")
        for ctrl, (iou_c, cons_c, gap, acc_c, how) in controls.items():
            row[f"{ctrl} match"] = how
            row[f"{ctrl} val gap"] = gap
            for metric, dp_v, c_v in (("iou", dp_iou, iou_c), ("consistency", dp_cons, cons_c)):
                b = boot_diff(dp_v - c_v, groups)
                comps.append({"arm": name, "control": ctrl, "metric": metric, "match": how, "val_gap": gap,
                              "within_tolerance": abs(gap) <= tol, "control_bal_acc_primary": acc_c,
                              "dp_mean": float(dp_v.mean()), "control_mean": float(c_v.mean()), **b,
                              "equivalent": bool(b["lo90"] > -margin and b["hi90"] < margin)})
        summary.append(row)
    s = pd.DataFrame(summary)
    cp = pd.DataFrame(comps)
    if len(cp):
        cp["p_holm"] = np.nan
        for _, g in cp.groupby(["metric", "control"]):
            cp.loc[g.index, "p_holm"] = holm(g.p.values)

    # ---- Pareto ----
    stem = pd.read_csv(os.path.join(a.results, "tables", "week17_stem_eps.csv")).set_index("arm")
    s["per_patient_eps_single_unit"] = [stem.loc[STEM_ARM[n], "max_eps_single_unit_stems"]
                                        if STEM_ARM.get(n) in stem.index else np.nan for n in s.arm]
    s["per_patient_eps_multi_unit"] = [stem.loc[STEM_ARM[n], "max_eps_multi_unit_stems"]
                                       if STEM_ARM.get(n) in stem.index else np.nan for n in s.arm]
    leak = {}
    for name, f in (("patient eps 16", "week19_lira_patient16.csv"),
                    ("slice cap m 2 (per-patient eps 32)", "week19_lira_m2.csv")):
        p = os.path.join(a.results, "tables", f)
        if os.path.exists(p):
            t = pd.read_csv(p).set_index("metric")
            leak[name] = float(t.loc["patient_online_auc", "mean"])
    s["lira_patient_auc"] = [leak.get(n, np.nan) for n in s.arm]
    objs = ["bal_acc_primary", "iou_best", "consistency_3"]
    par = []
    for B in (8, 16, 32):
        cand = s[s.per_patient_eps_single_unit <= B + 1e-9]
        for i, r in cand.iterrows():
            dominated = any((cand.loc[j, objs] >= r[objs]).all() and (cand.loc[j, objs] > r[objs]).any()
                            for j in cand.index if j != i)
            par.append({"budget": B, "arm": r.arm, "per_patient_eps": r.per_patient_eps_single_unit,
                        **{o: r[o] for o in objs}, "lira_patient_auc": r.lira_patient_auc,
                        "pareto_optimal": not dominated})
    pa_df = pd.DataFrame(par)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    s.to_csv(a.out + "_arms.csv", index=False)
    cp.to_csv(a.out + "_matched.csv", index=False)
    pa_df.to_csv(a.out + "_pareto.csv", index=False)
    md = [f"Primary-set Figshare tumour images with masks: {int(sel.sum())} images, {len(np.unique(groups))} persons.",
          "", "| Arm | n | Val bal. acc. | Bal. acc. (primary) | IoU best | IoU avg 1 / 5 / 10 | Avg 10 minus best (95% CI) "
          "| Consistency (3 / 5 seeds) | Per-patient eps (single / multi unit) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for _, r in s.iterrows():
        md.append(f"| {r.arm} | {r.n_seeds} | {r.val_bal_acc:.3f} | {r.bal_acc_primary:.3f} | {r.iou_best:.3f} | "
                  f"{r.get('iou_avg1', np.nan):.3f} / {r.get('iou_avg5', np.nan):.3f} / {r.get('iou_avg10', np.nan):.3f} | "
                  f"{r.get('avg10_minus_best', np.nan):+.3f} ({r.get('avg10_minus_best_lo95', np.nan):+.3f} to "
                  f"{r.get('avg10_minus_best_hi95', np.nan):+.3f}) | {r.consistency_3:.3f} / {r.consistency_5:.3f} | "
                  f"{r.per_patient_eps_single_unit:.2f} / {r.per_patient_eps_multi_unit:.2f} |")
    if len(cp):
        md += ["", f"Matched comparisons (DP minus control, bootstrap over persons; TOST margin {margin}, matching "
                   f"tolerance {tol} on validation balanced accuracy):", "",
               "| Arm | Control | Metric | Match | Val gap | Control bal. acc. | Difference (90% CI) | p (Holm) | "
               "Equivalent |", "|---|---|---|---|---|---|---|---|---|"]
        md += [f"| {r.arm} | {r.control} | {r.metric} | {r.match} | {r.val_gap:+.3f}{'' if r.within_tolerance else ' *'} | "
               f"{r.control_bal_acc_primary:.3f} | {r['diff']:+.3f} ({r.lo90:+.3f} to {r.hi90:+.3f}) | "
               f"{r.p_holm:.3g} | {'yes' if r.equivalent else 'no'} |" for _, r in cp.iterrows()]
        md += ["", "* matching gap above the tolerance."]
    if len(pa_df):
        md += ["", "Pareto set (maximise balanced accuracy, IoU and consistency at per-patient epsilon within the budget, "
                   "single-unit patients):", "", "| Budget | Arm | Per-patient eps | Bal. acc. | IoU | Consistency | "
               "LiRA patient AUC | Pareto-optimal |", "|---|---|---|---|---|---|---|---|"]
        md += [f"| {r.budget} | {r.arm} | {r.per_patient_eps:.2f} | {r.bal_acc_primary:.3f} | {r.iou_best:.3f} | "
               f"{r.consistency_3:.3f} | {r.lira_patient_auc:.3f} | {'yes' if r.pareto_optimal else 'no'} |"
               for _, r in pa_df.iterrows()]
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    return s, cp, pa_df


if __name__ == "__main__":
    main()
