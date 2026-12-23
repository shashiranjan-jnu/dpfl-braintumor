"""Supplementary tables from frozen files only (Step 5.2). CPU only.

    python scripts/make_supplement.py --out paper/supplement/tables.tex

Reads results/tables/*, results/ncc/*, results/audit/_baselines/* and the run
metrics of the reported grids, and writes LaTeX table environments (booktabs,
longtable) that paper/supplement/supplement.tex inputs. Every number in the
supplement therefore comes from a file listed in results/FROZEN_MANIFEST.json
or from a run of a frozen grid.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.aggregate import collect  # noqa: E402
from scripts.ncc_sensitivity import clean_metrics  # noqa: E402
from scripts.run_audit import grid_ids  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.join(ROOT, "results", "tables")
SCEN = {"natural3": "natural", "iid_k10": "IID, $K{=}10$", "udir0.5_k10": "unit Dir. 0.5, $K{=}10$"}


def scen(s: str) -> str:
    if s in SCEN:
        return SCEN[s]
    m = re.match(r"dir([\d.]+)_k(\d+)", str(s))
    return f"Dir. {m.group(1)}, $K{{=}}{m.group(2)}$" if m else str(s)


def regime(r: str) -> str:
    r = str(r)
    m = re.match(r"(patient )?eps ([\d.]+)", r)
    if m:
        return f"{'patient ' if m.group(1) else ''}$\\varepsilon={m.group(2)}$"
    m = re.match(r"weight noise ([\d.]+)", r)
    if m:
        return f"weight noise $s={m.group(1)}$"
    return r


def ORDER(label: str) -> tuple:
    m = re.search(r"([\d.]+)\$", label)
    eps = float(m.group(1)) if m else float("inf")
    return ("patient" in label, "weight" in label, -eps if "clip" not in label else -1e9)


def f3(x) -> str:
    return "--" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3f}"


def ci(r, n) -> str:
    if pd.isna(r.get(n)):
        return "--"
    lo, hi = r.get(n + "_lo"), r.get(n + "_hi")
    if lo is None or pd.isna(lo):
        return f3(r[n])
    return f"{r[n]:.3f} ({lo:.3f}, {hi:.3f})"


def table(label, caption, head, rows, align=None, long=False, small=True, note=None, resize=False) -> str:
    align = align or "l" * (len(head) - len(rows[0]) if False else 0) or "l" + "r" * (len(head) - 1)
    h = " & ".join(head) + r" \\"
    body = "\n".join(" & ".join(map(str, r)) + r" \\" for r in rows)
    size = (r"\scriptsize" if len(head) >= 8 else r"\footnotesize") if small else ""
    pre = f"{note}\n\n" if note else ""  # D153: explanatory text runs before the table, no notes under tables
    nt = ""
    if long:
        return pre + (f"{{{size}\n\\begin{{longtable}}{{{align}}}\n\\caption{{{caption}}}\\label{{{label}}}\\\\\n\\toprule\n{h}\n"
                f"\\midrule\n\\endfirsthead\n\\toprule\n{h}\n\\midrule\n\\endhead\n\\bottomrule\n\\endlastfoot\n"
                f"{body}\n\\end{{longtable}}}}{nt}\n\n")
    return pre + (f"\\begin{{table}}[H]\n\\centering{size}\n\\caption{{{caption}}}\\label{{{label}}}\n"
            + (r"\resizebox{\textwidth}{!}{" if len(head) >= 8 or resize else "{")
            + f"\\begin{{tabular}}{{{align}}}\n\\toprule\n{h}\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}}}{nt}\n"
            f"\\end{{table}}\n\n")


def cfg_label(r) -> str:
    alg = r.get("cfg.fl.algorithm", "fedavg")
    mode = r["cfg.fl.mode"]
    dp = bool(r.get("cfg.dp.enabled")) and r.get("cfg.dp.target_epsilon") not in (None, np.nan)
    eps = r.get("cfg.dp.target_epsilon")
    unit = "patient " if str(r.get("cfg.dp.unit", "")) in ("unit", "True", "true", "1") else ""
    if r.get("cfg.dp.enabled") and pd.notna(eps):
        reg = f"{unit}$\\varepsilon={eps:g}$"
    elif r.get("cfg.dp.enabled"):
        reg = f"{unit}clip only"
    else:
        reg = "no DP"
    if pd.notna(r.get("cfg.fl.weight_noise")) and r.get("cfg.fl.weight_noise"):
        reg = f"weight noise $s={r['cfg.fl.weight_noise']:g}$"
    return mode, scen(r["cfg.data.scenario"]), reg, alg, dp


# ---------------------------------------------------------------- tables
def s_ncc() -> str:
    c = json.load(open(os.path.join(ROOT, "results", "ncc", "curated_summary.json")))
    rows = []
    for thr, v in c["thresholds"].items():
        rel = v["cross_split_by_relation"]
        rows.append([thr, v["pairs"], v["pairs_same_unit"], v["pairs_cross_split"], rel.get("test-train", 0),
                     rel.get("test-val", 0), rel.get("train-val", 0), v["cross_split_flip_only"],
                     v["cross_split_label_conflicts"]])
    a = table("tab:s_ncc", "Part A of the NCC check, curated pairs at or above each threshold.",
              ["NCC $\\geq$", "Pairs", "Same unit", "Cross-split", "Test--train", "Test--val", "Train--val",
               "Mirror only", "Label conflict"], rows)
    q = c["test_nearest_other_split"]
    note = (f"Across the 813 test images, the NCC to the nearest image in another split has median {q['0.5']:.3f}, "
            f"90th percentile {q['0.9']:.3f} and maximum {q['max']:.4f}. "
            f"{c['test_images_at_or_above_near']} test images reach 0.95 and form the contaminated set.")
    r = json.load(open(os.path.join(ROOT, "results", "ncc", "removed_summary.json")))
    rows = [[d, v["n"], f"{v['ncc_median']:.4f}", f"{v['ncc_min']:.3f}", v["below_0.9"], v["below_0.95"],
             v["below_0.98"]] for d, v in r["by_phash_d"].items()]
    b = table("tab:s_ncc_b", "Part B of the NCC check, removed duplicates against their kept partner.",
              ["$d$", "Pairs", "Median NCC", "Min NCC", "$<0.90$", "$<0.95$", "$<0.98$"], rows)
    return a + note + "\n\n" + b


def s_full_clean() -> str:
    d = pd.read_csv(os.path.join(T, "week07_ncc_sensitivity.csv"))
    d = d.assign(_o=[ORDER(regime(x)) for x in d.regime]).sort_values(["mode", "scenario", "algorithm", "_o", "lr"])
    rows = [["central" if r["mode"] == "central" else scen(r["scenario"]),
             "SCAFFOLD" if r["algorithm"] == "scaffold" else "FedAvg" if r["mode"] == "federated" else "--",
             regime(r["regime"]), f"{r['lr']:g}",
             ci(r, "bal_acc"), ci(r, "bal_acc_clean"), f3(r["sens_N"]), f3(r["sens_N_clean"])]
            for _, r in d.iterrows()]
    return table("tab:s_full_clean", "Balanced accuracy on the full (813) and clean (747) test sets, mean (95\\% CI).",
                 ["Training", "Algorithm", "Regime", "lr", "Bal. acc. (full)", "Bal. acc. (clean)",
                  "sens$_N$ full", "sens$_N$ clean"], rows, align="llllrrrr", long=True)


def s_local() -> str:
    df = collect(os.path.join(ROOT, "results", "runs"), set(grid_ids(["week03_local"])))
    drop = set(open(os.path.join(ROOT, "results", "ncc", "contaminated_test_ids.txt")).read().splitlines())
    names = {0: "Figshare", 1: "SARTAJ", 2: "Br35H"}
    out = []
    for _, r in df.iterrows():
        if r["cfg.train.seed"] == 0:
            continue
        pred = pd.read_csv(os.path.join(ROOT, "results", "runs", r["run_id"], "predictions.csv"))
        out.append({"client": names[int(r["cfg.fl.local_client"])], "dp": "$\\varepsilon=8$" if r["cfg.dp.enabled"]
                    else "no DP", "full": r["test.balanced_accuracy"],
                    "clean": clean_metrics(pred, drop)["bal_acc"]})
    g = pd.DataFrame(out).groupby(["client", "dp"], sort=True).agg(n=("full", "size"), full=("full", "mean"),
                                                                     clean=("clean", "mean")).reset_index()
    rows = [[r["client"], r["dp"], r["n"], f3(r["full"]), f3(r["clean"])] for _, r in g.iterrows()]
    return table("tab:s_local", "Local-only baselines of the natural partition, seed means.",
                 ["Client", "Regime", "Seeds", "Bal. acc. (full)", "Bal. acc. (clean)"], rows)


def s_sources() -> str:
    d = pd.read_csv(os.path.join(T, "week07_source_controls.csv"))
    rows = [[r["mode"], scen(r["scenario"]), regime(r["regime"]), f3(r["bal_acc"]), f3(r["sartaj_bal_acc4"]),
             f3(r["figshare_bal_acc3"]), f3(r["tumour_sens"]), f3(r["spec_sartaj"]), f3(r["spec_br35h"])]
            for _, r in d.iterrows()]
    return table("tab:s_sources", "Per-source controls on the full test set, seed means.",
                 ["Mode", "Partition", "Regime", "Bal. acc.", "SARTAJ (4 cl.)", "Figshare (3 cl.)",
                  "Tumour sens.", "Spec. SARTAJ", "Spec. Br35H"], rows, align="lllrrrrrr", long=True)


def s_probe() -> str:
    d = pd.read_csv(os.path.join(T, "week07_audit_summary.csv"))
    rows = [[r["mode"], scen(r["scenario"]), regime(r["regime"]), ci(r, "probe_tumour"), ci(r, "probe_notumour")]
            for _, r in d.iterrows()]
    for name, fn in (("ImageNet initialisation", "probe_pretrained.json"), ("random network", "probe_random.json")):
        b = json.load(open(os.path.join(ROOT, "results", "audit", "_baselines", fn)))
        rows.append(["baseline", "--", name, f3(b["tumour_figshare_vs_sartaj"]["balanced_accuracy"]),
                     f3(b["notumour_sartaj_vs_br35h"]["balanced_accuracy"])])
    return table("tab:s_probe", "Source probe on penultimate features, balanced accuracy.",
                 ["Mode", "Partition", "Regime", "Tumour probe", "No-tumour probe"], rows, align="lllrr", long=True)


def s_loss_mia() -> str:
    full = pd.read_csv(os.path.join(T, "week07_mia_stratified.csv"))
    clean = pd.read_csv(os.path.join(T, "week07_clean_mia_stratified.csv"))
    m = full.merge(clean, on=["mode", "scenario", "regime"], suffixes=("", "_c"))
    rows = [[r["mode"], scen(r["scenario"]), regime(r["regime"]), f3(r["auc_pooled"]), f3(r["auc_within_stratum"]),
             f3(r["auc_pooled_c"]), f3(r["auc_within_stratum_c"]), f3(r["auc_figshare_c"])] for _, r in m.iterrows()]
    return table("tab:s_loss_mia", "Loss-threshold membership attack, AUC.",
                 ["Mode", "Partition", "Regime", "Pooled (full)", "Stratum (full)", "Pooled (clean)",
                  "Stratum (clean)", "Figshare (clean)"], rows, align="lllrrrrr", long=True)


def s_lira(sets=(("week07_clean_lira", "clean test set (747 images)"),
                 ("week07_lira", "full test set (813 images)"))) -> str:
    out = ""
    for f, name in sets:
        d = pd.read_csv(os.path.join(T, f + ".csv"))
        rows = [[regime(r["regime"]), r["n_seeds"], ci(r, "online_auc"), ci(r, "online_tpr_at_fpr_0.01"),
                 ci(r, "online_tpr_at_fpr_0.001"), ci(r, "online_patient_auc"), f3(r["offline_auc"]),
                 f3(r["offline_tpr_at_fpr_0.01"]), f3(r["offline_patient_auc"])] for _, r in d.iterrows()]
        out += table(f"tab:s_{f}", f"LiRA with the {name}, mean (95\\% CI) over five targets.",
                     ["Target", "$n$", "AUC", "TPR@1\\%", "TPR@0.1\\%", "Patient AUC", "Off. AUC", "Off. TPR@1\\%",
                      "Off. patient AUC"], rows, align="lrrrrrrrr")
    return out


def s_scaffold() -> str:
    d = pd.read_csv(os.path.join(T, "week06_scaffold_vs_fedavg.csv"))
    rows = []
    for _, r in d.iterrows():
        p, reg = [x.strip() for x in r["config"].split("|")]
        rows.append([scen(p), regime(reg), f3(r["fedavg"]), f3(r["scaffold_size"]), f"{r['diff']:+.3f}",
                     f"{r['p']:.4f}", f"{r['p_holm']:.3f}", f3(r["scaffold_uniform_seeds1to3"])])
    return table("tab:s_scaffold", "SCAFFOLD against FedAvg on the full test set.",
                 ["Partition", "Regime", "FedAvg", "SCAFFOLD (size)", "Diff.", "$p$", "$p$ Holm",
                  "SCAFFOLD (uniform)"], rows, align="llrrrrrr")


def s_fedprox() -> str:
    df = collect(os.path.join(ROOT, "results", "runs"),
                 set(grid_ids(["week06_select_fedprox", "week06_select_fedprox_ext"])))
    fa = collect(os.path.join(ROOT, "results", "runs"), set(grid_ids(["week03_select_fed"])))
    fa = fa[fa["cfg.train.seed"] == 0]
    key = ["cfg.data.scenario", "cfg.dp.target_epsilon", "cfg.optim.lr"]
    rows = []
    for k, g in df.groupby(key, dropna=False):
        base = fa[(fa["cfg.data.scenario"] == k[0]) & (fa["cfg.optim.lr"] == k[2]) &
                  ((fa["cfg.dp.target_epsilon"] == k[1]) | (fa["cfg.dp.target_epsilon"].isna() & pd.isna(k[1])))
                  & (fa["cfg.fl.algorithm"] == "fedavg")]
        b = base["best_val_loss"].min() if len(base) else np.nan
        vals = {m: v for m, v in zip(g["cfg.fl.mu"], g["best_val_loss"])}
        reg = "no DP" if pd.isna(k[1]) else f"$\\varepsilon={k[1]:g}$"
        rows.append([scen(k[0]), reg, f"{k[2]:g}", f3(b)] + [f3(vals.get(m, np.nan)) for m in (0.01, 0.1, 1.0, 10.0)])
    return table("tab:s_fedprox", "FedProx screening at seed 0, best validation loss.",
                 ["Partition", "Regime", "lr", "$\\mu=0$", "$\\mu=0.01$", "$\\mu=0.1$", "$\\mu=1$", "$\\mu=10$"],
                 rows, align="lllrrrrr", long=True)


def s_wn() -> str:
    df = collect(os.path.join(ROOT, "results", "runs"), set(grid_ids(["week07_wn_select"])))
    ref = collect(os.path.join(ROOT, "results", "runs"), set(grid_ids(["week03_fed_seeds_a", "week03_fed_seeds_b",
                                                                      "week03_select_fed"])))
    ref = ref[(ref["cfg.data.scenario"] == "natural3") & (ref["cfg.dp.target_epsilon"] == 8) &
              (ref["cfg.train.seed"] == 0) & (ref["cfg.optim.lr"] == 0.01) & (ref["cfg.fl.algorithm"] == "fedavg")]
    thr = ref["best_val_loss"].min()
    rows = []
    for _, r in df.sort_values("cfg.fl.weight_noise", ascending=False).iterrows():
        v = r["best_val_loss"]
        rows.append([f"{r['cfg.fl.weight_noise']:g}", "yes" if r["diverged"] else "no", f3(v),
                     "yes" if (not r["diverged"]) and pd.notna(v) and v <= thr else "no"])
    s = pd.read_csv(os.path.join(T, "week07_wn_seeds_summary.csv"))
    note = (f"The reference of the selection rule, the seed-0 validation loss of record-level $\\varepsilon=8$ FedAvg "
            f"on the natural partition, was {thr:.3f}. Over seeds 1 to 5 on the full test set, "
            + " and ".join(f"{regime(r['regime'])} reached a balanced accuracy of {r['bal_acc']:.3f}, 95\\% CI "
                           f"{r['bal_acc_lo']:.3f} to {r['bal_acc_hi']:.3f}" for _, r in s.iterrows())
            + ".")
    return table("tab:s_wn", "Selection of the weight-noise level $s$ at seed 0.",
                 ["$s$", "Diverged", "Best val. loss", "Meets reference"], rows, align="rrrr", note=note)


def s_lr() -> str:
    rows = []
    for f, grid in (("week03_lr_selection", "week03_select_fed"), ("week04_lr_selection_unit", "week04_select_unit"),
                    ("week04_lr_selection_udir", "week04_select_udir")):
        d = pd.read_csv(os.path.join(T, f + ".csv"))
        meta = collect(os.path.join(ROOT, "results", "runs"), set(d.run_id))
        keep = ["run_id", "cfg.fl.mode", "cfg.data.scenario", "cfg.dp.enabled", "cfg.dp.target_epsilon",
                "cfg.fl.algorithm"] + [c for c in ("cfg.dp.unit", "cfg.fl.weight_noise") if c in meta]
        d = d.merge(meta[keep], on="run_id", how="left")
        for _, r in d.iterrows():
            mode, sc, reg, alg, _ = cfg_label(r)
            rows.append([sc, reg, f"{r['lr']:g}", f3(r["best_val_loss"]), f3(r["val_bal_acc_at_best"]),
                         "\\checkmark" if r["selected"] else ""])
    return table("tab:s_lr", "Learning-rate selection at seed 0, federated models.",
                 ["Partition", "Regime", "lr", "Best val. loss", "Val. bal. acc.", "Selected"], rows,
                 align="llrrrc", long=True)


def s_h5() -> str:
    d = pd.read_csv(os.path.join(T, "week05_h5_mechanism.csv"))
    rows = [[r["K"], regime(r["regime"]), f"{r['n_min']}/{r['n_median']}/{r['n_max']}", f"{r['sigma']:.3f}",
             f"{r['agg_noise_std']:.4f}", f"{r['bal_acc']:.3f} ({r['lo']:.3f}, {r['hi']:.3f})", f3(r["sens_M"])]
            for _, r in d.sort_values(["regime", "K"]).iterrows()]
    return table("tab:s_h5", "Client count at fixed data on the full test set.",
                 ["$K$", "Regime", "Client size min/med./max", "$\\sigma$", "Agg. noise s.d.", "Bal. acc.",
                  "sens$_M$"], rows, align="rlrrrrr")


def s_xai() -> str:
    d = pd.read_csv(os.path.join(T, "week07_audit_summary.csv"))
    d = d[d["mode"] == "central"]
    rows = []
    for _, r in d.iterrows():
        for m, name in (("gradcam", "Grad-CAM"), ("gradcampp", "Grad-CAM++"), ("ig", "Int. Gradients")):
            rows.append([regime(r["regime"]), name] + [f3(r[f"{m}_{k}"]) for k in
                                                       ("pointing", "iou15", "energy", "deletion", "insertion")])
    return table("tab:s_xai", "Localisation and faithfulness of three attribution methods, central models.",
                 ["Regime", "Method", "Pointing", "IoU top 15\\%", "Energy in mask", "Deletion", "Insertion"], rows,
                 align="llrrrrr", long=True)


def s_rand() -> str:
    d = pd.read_csv(os.path.join(T, "week07_audit_summary_per_run.csv"))
    rc = [c for c in d.columns if c.startswith("rand.")]
    d = d.dropna(subset=rc, how="all")
    meta = collect(os.path.join(ROOT, "results", "runs"), set(d.run_id))
    d = d.merge(meta[["run_id", "cfg.fl.mode", "cfg.data.scenario", "cfg.dp.enabled", "cfg.dp.target_epsilon",
                      "cfg.fl.algorithm"] + [c for c in ("cfg.dp.unit", "cfg.fl.weight_noise") if c in meta]],
                on="run_id", how="left", suffixes=("_x", ""))
    lab = {"rand.gradcam.full": "Grad-CAM, all layers", "rand.gradcam.top": "Grad-CAM, last block",
           "rand.ig.full": "IG, all layers", "rand.ig.top": "IG, last block"}
    short = [lab.get(c, c) for c in rc]
    d["reg"] = [cfg_label(r)[2] for _, r in d.iterrows()]
    d = d.iloc[sorted(range(len(d)), key=lambda i: ORDER(d["reg"].iloc[i]))]
    rows = [[r["reg"]] + [f3(r[c]) for c in rc] for _, r in d.iterrows()]
    return table("tab:s_rand", "Randomisation check, Spearman correlation with re-initialised networks.", ["Regime"] + short, rows,
                 align="l" + "r" * len(rc))


def s_border() -> str:
    d = pd.read_csv(os.path.join(T, "week07_xai_border.csv"))
    rows = [[r["mode"], scen(r["scenario"]), regime(r["regime"]), f3(r["gc_border"]), f3(r["border_chance"]),
             f3(r["gc_outside"]), f3(r["outside_chance"]), f3(r["l3_pointing"]), f3(r["l3_iou15"]),
             f3(r["consistency_iou"])] for _, r in d.iterrows()]
    return table("tab:s_border", "Border rim, layer-3 Grad-CAM and cross-seed consistency.",
                 ["Mode", "Partition", "Regime", "Rim", "Rim chance", "Outside", "Outside chance", "L3 pointing",
                  "L3 IoU", "Consistency"], rows, align="lllrrrrrrr", long=True)


def s_eps() -> str:
    grids = ["week03_central", "week04_unit_central", "week04_unit_central_ext", "week03_fed_seeds_a",
             "week03_fed_seeds_b", "week04_unit_fed", "week04_udir_seeds", "week05_client_count",
             "week05_client_count_lr"]
    df = collect(os.path.join(ROOT, "results", "runs"), set(grid_ids(grids)))
    df = df[df["cfg.dp.enabled"].astype(bool) & df["cfg.dp.target_epsilon"].notna()]
    rows = []
    for _, g in df.groupby(["cfg.fl.mode", "cfg.data.scenario", "cfg.dp.target_epsilon",
                            df.get("cfg.dp.unit", pd.Series("", index=df.index)).fillna("")], sort=True):
        r = g.iloc[0]
        unit = str(r.get("cfg.dp.unit", "")) not in ("", "nan", "None", "False")
        rows.append([r["cfg.fl.mode"], scen(r["cfg.data.scenario"]), "patient" if unit else "image",
                     f"{r['cfg.dp.target_epsilon']:g}", f"{r['sigma']:.3f}", f"{g['epsilon'].mean():.2f}",
                     f"{g['epsilon_k2'].mean():.2f}" if r["cfg.fl.mode"] != "central" and g["epsilon_k2"].notna().any()
                     else "--",
                     f"{g['unit_epsilon_worst'].mean():.2f}" if unit and g["unit_epsilon_worst"].notna().any() else "--"])
    return table("tab:s_eps", "Accounted privacy loss of every private configuration.",
                 ["Mode", "Partition", "Unit", "Target $\\varepsilon$", "$\\sigma$", "$\\varepsilon$",
                  "$\\varepsilon_{k=2}$", "Worst-unit $\\varepsilon$"], rows, align="lllrrrrr", long=True,
                 note="Central models used the learning rate 0.02 fixed in pilot runs on the same training data, so "
                      "their selection cost is disclosed but not composed. The natural partition splits 11 units "
                      "across two clients, which raises its worst-unit guarantee.")


def s_mediation() -> str:
    d = pd.read_csv(os.path.join(T, "week07_xai_mediation.csv"))
    if "level" not in d:
        d["level"] = "model"
    rows = [[r["level"], r["metric"].replace("%", "\\%"), r["n_models"], f3(r["pearson_r_accuracy"]),
             "$<0.001$" if r["p_r"] < 0.001 else f3(r["p_r"]), f3(r["b_accuracy"]), f"{r['b_sigma']:.4f}",
             f3(r["p_sigma"])] for _, r in d.iterrows()]
    return table("tab:s_mediation", "Explanation quality against accuracy and noise multiplier.",
                 ["Level", "Metric", "Points", "$r$", "$p$", "$b$ accuracy", "$b$ $\\sigma$", "$p$ ($\\sigma$)"], rows,
                 align="llrrrrrr")


def s_matched() -> str:
    d = pd.read_csv(os.path.join(T, "week07_mia_matched.csv"))
    d = d[d.metric == "tpr_at_fpr_0.01"]
    names = {"pooled": "all", "matched": "matched", "figshare": "Figshare"}
    rows = []
    for _, r in d.iterrows():
        pv = lambda p: "--" if pd.isna(p) else ("$<0.001$" if p < 0.001 else f3(p))
        rows.append([regime(r["regime"]).replace("weight noise", "w.\\ noise"), names[r["variant"]],
                     f"{r['mean']:.3f} ({r['lo']:.3f}, {r['hi']:.3f})", pv(r["p_vs_nominal"]), pv(r["p_vs_floor"]),
                     f"{int(r['n_mem'])}", f"{int(r['n_non'])} ({r['ess_non']:.0f})"])
    return table("tab:s_matched", "LiRA TPR at 1\\% FPR with composition-matched non-members.",
                 ["Target", "Non-members", "TPR@1\\% (95\\% CI)", "$p$ vs 0.01", "$p$ vs $s=0.5$", "Members",
                  "Non-members (ESS)"], rows, align="llrrrrr")


def s_class() -> str:
    d = pd.read_csv(os.path.join(T, "week07_class_sensitivity.csv"))
    cols = ["sens_glioma", "sens_meningioma", "sens_notumor", "sens_pituitary", "tumour_missed"]
    order = ["Central, no DP", "Central, clip only", "Central, eps 8", "Central, eps 3", "Central, eps 1",
             "Central, patient, clip only", "Central, patient, eps 64", "Central, patient, eps 32",
             "Central, patient, eps 16", "Central, patient, eps 8", "Central, patient, eps 3", "FedAvg natural, no DP",
             "FedAvg natural, eps 8", "FedAvg natural, eps 3", "FedAvg natural, eps 1", "FedAvg natural, patient, eps 8",
             "FedAvg, weight noise s=0.003"]
    d = d.set_index("regime").loc[[o for o in order if o in set(d.regime)]].reset_index()
    lab = lambda x: re.sub(r"eps ([0-9.]+)", lambda m: "$\\varepsilon=" + m.group(1) + "$", x).replace("s=0.003", "$s=0.003$")
    rows = [[lab(r["regime"])] + [ci(r, c) for c in cols] for _, r in d.iterrows()]
    return table("tab:s_class", "Per-class sensitivity on the clean test set, mean (95\\% CI) over five seeds.",
                 ["Setting", "Glioma", "Meningioma", "No tumour", "Pituitary", "Missed tumour"], rows,
                 align="lrrrrr", note="Clean test images per class are 291 glioma, 188 meningioma, 60 no tumour and "
                 "208 pituitary. Missed tumour is the share of tumour images predicted as no tumour. The $t$-intervals "
                 "are not truncated to $[0, 1]$.", resize=True)


# ---------------------------------------------------------------- Phase 7 and primary-set tables (D99)
RES = os.path.join(ROOT, "results")
METHODS_SEC = "S1"  # "S13" in the archived full supplement
D3 = True  # three decimals everywhere in the article supplement (D167), False for the archived full supplement


def three_decimals(tex: str) -> str:
    """Pad exact values with one or two decimals (rates, thresholds, tolerances, partitions) to three, and round the
    four-decimal noise multipliers of the configuration names. Measured values are already written with three."""
    tex = re.sub(r"(?<=sigma=)(\d+\.\d{4})(?!\d)", lambda m: f"{float(m.group(1)):.3f}", tex)
    return re.sub(r"(?<![\d.])(\d+)\.(\d{1,2})(?!\d|\.\d|\\%)", lambda m: f"{m.group(1)}.{m.group(2):0<3}", tex)


def pv(p) -> str:
    return "--" if p is None or pd.isna(p) else ("$<0.001$" if p < 0.001 else f"{p:.3f}")


def arm(a: str) -> str:
    a = str(a).replace(" (k_max 32 data)", "")
    a = re.sub(r"eps ([0-9.]+)", lambda m: "$\\varepsilon=" + m.group(1) + "$", a)
    a = re.sub(r"sigma ([0-9.]+)", lambda m: "$\\sigma=" + m.group(1) + "$", a)
    return a.replace("s=0.003", "$s=0.003$").replace("_", "\\_")


def s_screen() -> str:
    j = json.load(open(os.path.join(RES, "screen", "recal_img", "summary.json")))
    nd, np_ = (3, 3) if D3 else (4, 2)
    rows = []
    for r in j["recall"]:
        lv = r["true_level"]
        rows.append([lv, f"{j['thresholds_recal'][lv]:.{nd}f}" if lv in j["thresholds_recal"] else "pixel-identical",
                     f"{j['thresholds_pairwise'][lv]:.{nd}f}" if lv in j["thresholds_pairwise"] else "--",
                     f"{j['pairwise_thresholds_per_image_rate'][lv]:.{nd}f}" if lv in j["pairwise_thresholds_per_image_rate"] else "--",
                     f"{r['shortlist_recall']:.3f}", f"{r['found_recal']:.3f}"])
    ms, md = j["match_rate_at_recal"]["same_stem"], j["match_rate_at_recal"]["different_stem"]
    note = (f"The per-image thresholds of Section {METHODS_SEC} were set against the {j['n_null_images']} Figshare images of "
            "other identifier stems. Per-pair thresholds were set on "
            f"{j['n_hard_negatives']} hard different-patient pairs, and the table gives their per-image rate for comparison. "
            "Recall counts copies found at any level after the shortlist. At the per-image "
            "thresholds, same-stem pairs matched at " + ", ".join(f"{k} {100 * ms[k]:.{np_}f}\\%" for k in ms) +
            ", and different-stem pairs at " + ", ".join(f"{k} {100 * md[k]:.3f}\\%" for k in md) + ".")
    return table("tab:s_screen", "Five-level copy screen, thresholds and recall.",
                 ["Level", "Per-image threshold", "Per-pair threshold", "Per-image rate of per-pair threshold",
                  "Shortlist recall", "Recall"], rows, align="lrrrrr", note=note, resize=True)


def s_primary_all() -> str:
    d = pd.read_csv(os.path.join(T, "week23_primary.csv"))
    d = d[d.local_client.isna()]
    rows = [[d_mode, scen(r["scenario"]), r["algorithm"] if r["mode"] == "federated" else "--", regime(r["regime"]),
             f"{r['lr']:g}", r["n_seeds"], f3(r["clean"]), f"{r['primary']:.3f} ({r['primary_lo']:.3f}, {r['primary_hi']:.3f})",
             f"{r['primary_minus_clean']:+.3f}"]
            for _, r in d.iterrows() for d_mode in [r["mode"]]]
    rows.sort(key=lambda x: (x[0], x[1], x[2], x[3], x[4]))
    return table("tab:s_primary_all", "Balanced accuracy of every base-grid configuration on the clean and primary test sets.",
                 ["Mode", "Partition", "Algorithm", "Regime", "lr", "$n$", "Clean (747)", "Primary (602)",
                  "Change"], rows, align="lllllrrrr", long=True)


def s_class_primary() -> str:
    d = pd.read_csv(os.path.join(T, "week23_primary_class.csv"))
    cols = ["sens_glioma", "sens_meningioma", "sens_notumor", "sens_pituitary", "tumour_missed", "bal_acc"]
    rows = [["selected" if r["source"].startswith("tuned") else "base grid",
             arm(r["regime"].replace("FedAvg natural, ", "FedAvg, "))]
            + [ci(r, c) for c in cols] for _, r in d.iterrows()]

    def order(row):  # selected rate first; central before FedAvg; record before patient; no DP, clip only, then eps down
        rate, setting = row[0], row[1]
        eps = re.search(r"varepsilon=(\d+)", setting)
        level = (0 if "no DP" in setting else 1 if "clip only" in setting else 2 if "weight noise" in setting else 3,
                 -int(eps.group(1)) if eps else 0)
        return (rate != "selected", setting.startswith("FedAvg"), "patient" in setting, level)
    rows.sort(key=order)
    return table("tab:s_class_primary", "Per-class sensitivity on the primary test set.",
                 ["Rate", "Setting", "Glioma", "Meningioma", "No tumour", "Pituitary", "Missed tumour",
                  "Balanced accuracy"], rows,
                 align="llrrrrrr", resize=True, note="In Table~\\ref{tab:s_class_primary}, base-grid rows use the central "
                 "rate of 0.02 and the selected federated rate, and FedAvg rows use the natural partition. The primary "
                 "test set holds 151 glioma, 187 meningioma, 56 no-tumour and 208 pituitary images, and the missed-tumour "
                 "rate is the share of tumour images predicted as no tumour.")


def s_selection() -> str:
    from scripts.selection_epsilon import arm_name, config_key
    import yaml
    rows = []
    for tab, data in (("week16_central_lr_selection", "full"), ("week17_slicecap_lr_all_selection", "$k_{\\max}=32$")):
        d = pd.read_csv(os.path.join(T, f"{tab}.csv"))
        for _, r in d.iterrows():
            cfg = yaml.safe_load(open(os.path.join(RES, "runs", r.run_id, "config.yaml")))
            rows.append([data, arm(arm_name(cfg["dp"]) if cfg["dp"]["enabled"] else "no DP"), f"{r.lr:g}",
                         f"{r.best_val_loss:.4f}", f3(r.val_bal_acc_at_best), "yes" if r.selected else ""])
    return table("tab:s_selection", "Learning-rate selection at seed 0, central models.",
                 ["Data", "Configuration", "lr", "Best val.\\ loss", "Val.\\ bal.\\ acc.", "Selected"], rows,
                 align="llrrrl", long=True)


def s_tuned() -> str:
    d = pd.read_csv(os.path.join(T, "week18_tuned.csv"))
    rows = [[arm(r["arm"]), "selected" if r["which"] == "selected" else "base grid", f"{r['lr']:g}",
             f"{r['primary']:.3f} ({r['primary_lo']:.3f}, {r['primary_hi']:.3f})", ci(r, "clean_L4"), ci(r, "v1_clean"),
             f3(r["patient_epsilon_worst"])] for _, r in d.iterrows()]
    return table("tab:s_tuned", "Central configurations at the selected and the fixed learning rate.",
                 ["Configuration", "Rate", "lr", "Primary (602)", "Screened to L4 (741)", "Clean (747)",
                  "Per-patient $\\varepsilon$"], rows, align="lllrrrr", resize=True,
                 note="In Table~\\ref{tab:s_tuned}, the fixed rate is 0.02, and the per-patient $\\varepsilon$ "
                 "column applies to record-level runs on the trimmed data and gives the value of the largest "
                 "admissible patient.")


def s_selection_eps() -> str:
    d = pd.read_csv(os.path.join(T, "week22_selection_eps.csv"))
    rows = [["full" if r["data"].startswith("full") else "$k_{\\max}=32$", arm(r["arm"]), f"{r['lr_selected']:g}",
             f"{r['eps_1']:.2f}", f"{r['eps_4']:.2f}", f"{r['eps_5']:.2f}",
             "--" if pd.isna(r["patient_eps_1"]) else f"{r['patient_eps_1']:.2f}",
             "--" if pd.isna(r["patient_eps_5"]) else f"{r['patient_eps_5']:.2f}"] for _, r in d.iterrows()]
    return table("tab:s_selection_eps", "Privacy cost of learning-rate selection.",
                 ["Data", "Configuration", "lr", "$\\varepsilon$, 1 run", "4 runs", "5 runs", "Per patient, 1 run",
                  "Per patient, 5 runs"], rows, align="llrrrrrr", resize=True,
                 note="Table~\\ref{tab:s_selection_eps} uses $\\delta=10^{-5}$. Stated $\\varepsilon$ uses the "
                 "accountant of the run, per image or per unit, per-patient values come from the PLD accountant for "
                 "the worst patient, and five runs compose the four selection runs and the released run.")


def s_stem() -> str:
    d = pd.read_csv(os.path.join(T, "week17_stem_eps.csv"))
    def data_arm(a):
        data, rest = a.split(" ", 1)
        return ("full" if data == "v1" else "$k_{\\max}=32$"), arm(rest.replace("eps_p", "per-patient eps"))
    rows = [[*data_arm(r["arm"]), f"{r['sigma']:.3f}", f"{r['median_eps']:.2f}",
             f"{r['max_eps_single_unit_stems']:.2f}", f"{r['max_eps_multi_unit_stems']:.2f}"] for _, r in d.iterrows()]
    return table("tab:s_stem", "Per-patient $\\varepsilon$ with Figshare identifier stems as patients.",
                 ["Data", "Mechanism", "$\\sigma$", "Median", "Max., single unit", "Max., multi-unit"], rows,
                 align="llrrrr", long=True, note="Central training in Table~\\ref{tab:s_stem} covers 115 training "
                 "patients, of whom 110 form one unit and 5 span up to 4 units. Full data use all 2610 training images, "
                 "and $k_{\\max}=32$ trims the training data to 32 slices per unit.")


def s_holm() -> str:
    d = pd.read_csv(os.path.join(T, "week21_phase7_stats.csv"))
    rows = [[arm(r["arm"]), arm(r["reference"]), f3(r["mean_arm"]), f3(r["mean_ref"]), f"{r['diff']:+.3f}",
             f"{r['ci95_lo']:+.3f} to {r['ci95_hi']:+.3f}", pv(r["p"]), pv(r["p_holm"])] for _, r in d.iterrows()]
    return table("tab:s_holm", "Pre-specified comparisons on the primary test set.",
                 ["Configuration", "Reference", "Mean", "Reference mean", "Diff.", "95\\% CI", "$p$", "$p$ Holm"], rows,
                 align="llrrrrrr", resize=True,
                 note="Table~\\ref{tab:s_holm} uses Welch $t$-tests over five seeds per configuration with Holm "
                 "correction within each family, and its 95\\% CI is the Welch--Satterthwaite interval of the "
                 "difference.")


def s_slopes_primary() -> str:
    d = pd.read_csv(os.path.join(T, "week23_primary_slopes.csv"))
    rows = [[regime(r["regime"]), f"{r['lr']:g}", f"{r['clean_slope']:+.3f}", pv(r["clean_p"]),
             f"{r['primary_slope']:+.3f}", pv(r["primary_p"]), f3(r["primary_K3"]), f3(r["primary_K15"])]
            for _, r in d.iterrows()]
    return table("tab:s_slopes_primary", "Client-count slope of balanced accuracy on $\\ln K$.",
                 ["Regime", "lr", "Clean slope", "$p$", "Primary slope", "$p$", "Primary, $K=3$", "Primary, $K=15$"],
                 rows, align="lrrrrrrr", resize=True,
                 note="The slopes in Table~\\ref{tab:s_slopes_primary} use Dirichlet partitions with $\\alpha=0.5$ and "
                 "$K$ of 3, 5, 10 and 15, with 20 runs per row.")


def s_scaffold_primary() -> str:
    d = pd.read_csv(os.path.join(T, "week23_primary_scaffold.csv"))
    # the uniform server average of the original algorithm, full test set, seeds 1 to 3 (formerly its own table)
    uni = pd.read_csv(os.path.join(T, "week06_scaffold_vs_fedavg.csv")).set_index("config")["scaffold_uniform_seeds1to3"]
    rows = []
    for _, r in d.iterrows():
        sc_, rg = r["config"].split(" | ")
        rows.append([scen(sc_), regime(rg), f"{r['lr']:g}", f3(r["full_fedavg"]), f3(uni[r["config"]]),
                     f"{r['full_diff']:+.4f}", pv(r["full_p_holm"]),
                     f3(r["primary_fedavg"]), f3(r["primary_scaffold"]), f"{r['primary_diff']:+.4f}",
                     pv(r["primary_p_holm"])])
    return table("tab:s_scaffold_primary", "Size-weighted SCAFFOLD against FedAvg on the full and primary test sets.",
                 ["Partition", "Regime", "lr", "Full FedAvg", "Full uniform", "Full diff.", "$p$ Holm",
                  "Primary FedAvg", "Primary SCAFFOLD", "Primary diff.", "$p$ Holm"], rows,
                 align="llrrrrrrrrr", resize=True,
                 note="Table~\\ref{tab:s_scaffold_primary} uses paired $t$-tests over five seeds with Holm correction "
                 "over 15 configurations. Its uniform column gives the uniform server average of the original algorithm "
                 "on the full test set as a mean over seeds 1 to 3.")


def s_gravpp_primary() -> str:
    d = pd.read_csv(os.path.join(T, "week27_gravpp_primary.csv"))
    rows = [[scen(r["partition"]), regime(r["regime"]), f"{r['lr']:g}", f"{r['n_largest_share']:.3f}",
             f"{r['n3_largest_share']:.3f}", f3(r["fedavg"]), f3(r["scaffold"]),
             f"{r['gravpp']:.3f} ({r['gravpp_lo']:.3f}, {r['gravpp_hi']:.3f})", f"{r['primary_diff']:+.3f}",
             pv(r["primary_p_holm"]), f"{int(r['gravpp_runs_zero_recall'])}/5"] for _, r in d.iterrows()]
    return table("tab:s_gravpp_primary", "Grav++ against FedAvg and size-weighted SCAFFOLD on the primary test set.",
                 ["Partition", "Regime", "lr", "Largest $n/N$", "Largest $n^3$", "FedAvg", "SCAFFOLD", "Grav++",
                  "Diff.", "$p$ Holm", "Zero recall"], rows, align="llrrrrrrrrr", resize=True,
                 note="Table~\\ref{tab:s_gravpp_primary} uses seeds 1 to 5 at the FedAvg learning rate. Its largest "
                 "$n/N$ and $n^3$ columns give the share of the largest client under size weights and under weights "
                 "proportional to $n_j^3$, the difference is Grav++ minus FedAvg paired over seeds with Holm correction "
                 "over 15 configurations, and zero recall counts runs with a class never predicted on the primary set.")


def s_gravpp_mechanism() -> str:
    d = pd.read_csv(os.path.join(T, "week27_gravpp_mechanism.csv"))
    g = d.groupby(["scenario", "regime"], sort=False).agg(
        w1=("w1_vs_n3_maxdiff", "max"), big=("w_largest_mean", "mean"), n=("n_largest_share", "first"),
        n3=("n3_largest_share", "first"), s2=("sum_w2_mean", "mean"), s2f=("sum_w2_fedavg", "first"),
        nv=("noise_var_ratio", "mean")).reset_index()
    order = {s: i for i, s in enumerate(["natural3", "iid_k10", "dir0.1_k10", "dir0.5_k10", "dir5.0_k10"])}
    rk = {"no DP": 0, "eps 8": 1, "eps 3": 2}
    g = g.assign(_a=g.scenario.map(order), _b=g.regime.map(rk)).sort_values(["_a", "_b"])
    rows = [[scen(r.scenario), regime(r.regime), f"{r.n:.3f}", f"{r.n3:.3f}", f"{r.big:.3f}", f"{r.w1:.3f}",
             f"{r.s2f:.3f}", f"{r.s2:.3f}", "--" if pd.isna(r.nv) else f"{r.nv:.3f}"] for r in g.itertuples()]
    return table("tab:s_gravpp_mechanism", "Grav++ aggregation weights against client size.",
                 ["Partition", "Regime", "Largest $n/N$", "Largest $n^3$", "Grav++ largest", "Gap to $n^3$",
                  "$\\sum w^2$ size", "$\\sum w^2$ Grav++", "Noise var.\\ ratio"], rows, align="llrrrrrrr",
                 resize=True,
                 note="Over seeds 1 to 5, Table~\\ref{tab:s_gravpp_mechanism} gives the client shares of "
                 "Table~\\ref{tab:s_gravpp_primary}, the mean Grav++ weight of the largest client over 100 rounds, the "
                 "largest absolute gap between the round-1 Grav++ weights and the $n_j^3$ shares over clients and "
                 "seeds, the mean over rounds of $\\sum_j w_j^2$ under size weights and under Grav++, and the variance "
                 "of the DP noise in the aggregate under Grav++ relative to size weights.")

def s_lira_primary() -> str:
    d = pd.read_csv(os.path.join(T, "week23_mia_primary.csv"))
    names = {"pooled": "all", "matched": "matched", "figshare": "Figshare"}
    mets = {"tpr_at_fpr_0.01": "TPR@1\\%", "tpr_at_fpr_0.001": "TPR@0.1\\%", "auc": "AUC"}
    rows = [[regime(r["regime"]).replace("weight noise", "w.\\ noise"), names[r["variant"]], mets[r["metric"]],
             f"{r['mean']:.3f} ({r['lo']:.3f}, {r['hi']:.3f})", pv(r["p_vs_nominal"]), pv(r["p_vs_floor"]),
             f"{int(r['n_non'])} ({r['ess_non']:.0f})"] for _, r in d.iterrows()]
    return table("tab:s_lira_primary", "Online LiRA against FedAvg on the natural partition.",
                 ["Target", "Non-members", "Metric", "Mean (95\\% CI)", "$p$ vs nominal", "$p$ vs $s=0.5$",
                  "Non-members (ESS)"], rows, align="lllrrrr", long=True,
                 note="In Table~\\ref{tab:s_lira_primary}, the 602 primary test images serve as non-members, values "
                 "average five targets and the nominal levels are 0.01, 0.001 and 0.5.")


def s_lira_p7() -> str:
    rows = []
    names = {"image_auc": "image, AUC", "image_tpr_at_fpr_0.01": "image, TPR@1\\%",
             "image_matched_auc": "image matched, AUC", "image_matched_tpr_at_fpr_0.01": "image matched, TPR@1\\%",
             "image_figshare_auc": "Figshare, AUC", "image_figshare_tpr_at_fpr_0.01": "Figshare, TPR@1\\%",
             "image_figshare_matched_auc": "Figshare matched, AUC",
             "image_figshare_matched_tpr_at_fpr_0.01": "Figshare matched, TPR@1\\%",
             "patient_online_auc": "patient online, AUC", "patient_online_tpr_at_fpr_0.1": "patient online, TPR@10\\%",
             "patient_offline_auc": "patient offline, AUC", "patient_offline_tpr_at_fpr_0.1": "patient offline, TPR@10\\%"}
    for tag, lab in (("patient16", "patient $\\varepsilon=16$"), ("m2", "cap $m=2$, per-patient $\\varepsilon=32$")):
        f = os.path.join(T, f"week24_lira_{tag}_matched.csv")
        if not os.path.exists(f):
            continue
        for _, r in pd.read_csv(f).iterrows():
            rows.append([lab, names.get(r["metric"], r["metric"]), f"{r['mean']:.3f} ({r['lo']:.3f}, {r['hi']:.3f})",
                         f"{r['nominal']:g}", pv(r["p_vs_nominal"])])
    return table("tab:s_lira_p7", "Online LiRA against central patient-level DP and the slice cap.", ["Target", "Attack, metric", "Mean (95\\% CI)", "Nominal", "$p$"],
                 rows, align="llrrr", long=True,
                 note="Table~\\ref{tab:s_lira_p7} averages five targets attacked with 16 shadow models. Image-level "
                 "attacks compare all members with the 602 primary non-members, matched to the members' source and "
                 "class mix where stated, and patient-level attacks compare 107 member and 34 non-member persons with "
                 "identifier stems as patients.")


def s_canary() -> str:
    d = pd.read_csv(os.path.join(T, "week19_canary.csv"))
    rows = [[r["config"].replace("eps", "$\\varepsilon$").replace("natural3", "natural"), r["n_runs"],
             f"{r['auc_mean']:.3f} ({r['auc_min']:.3f}, {r['auc_max']:.3f})"]
            + [f"{int(r[f'correct_k{k}'])}/{int(r[f'r_k{k}'])}, {r[f'eps_lb_k{k}']:.2f}" for k in (5, 10, 20)]
            for _, r in d.iterrows()]
    return table("tab:s_canary", "One-run canary audit.",
                 ["Configuration", "Runs", "Canary AUC (range)", "$k=5$", "$k=10$", "$k=20$"], rows,
                 align="lrrrrr", resize=True,
                 note="Each cell of Table~\\ref{tab:s_canary} gives the correct guesses and the 95\\% lower bound on "
                 "$\\varepsilon$ for $k$ guesses per side per run, and $k=10$ was fixed before any run.")


def s_xai_matched() -> str:
    d = pd.read_csv(os.path.join(T, "week20_xai_matched.csv"))
    rows = [[arm(r["arm"]), r["control"], "IoU" if r["metric"] == "iou" else "consistency", r["match"],
             f"{r['val_gap']:+.3f}{'*' if not r['within_tolerance'] else ''}", f"{r['diff']:+.3f}",
             f"({r['lo90']:+.3f}, {r['hi90']:+.3f})", pv(r["p_holm"]), "yes" if r["equivalent"] else "no"]
            for _, r in d.iterrows()]
    return table("tab:s_xai_matched", "Grad-CAM quality of DP configurations minus accuracy-matched controls.",
                 ["Configuration", "Control", "Metric", "Match", "Val.\\ gap", "Diff.", "90\\% CI", "$p$ Holm",
                  "Equivalent"], rows, align="lllllrrrl", long=True,
                 note="Table~\\ref{tab:s_xai_matched} uses 504 primary Figshare test images of 35 persons, applies the "
                 f"equivalence rule of Section {METHODS_SEC} and marks with an asterisk a validation accuracy gap above the "
                 "tolerance of 0.01.")


def s_xai_arms() -> str:
    d = pd.read_csv(os.path.join(T, "week20_xai_arms.csv"))
    rows = [[arm(r["arm"]), f3(r["val_bal_acc"]), f3(r["bal_acc_primary"]), f3(r["iou_best"]),
             f"{r['iou_avg1']:.3f}/{r['iou_avg5']:.3f}/{r['iou_avg10']:.3f}",
             f"{r['avg10_minus_best']:+.3f} ({r['avg10_minus_best_lo95']:+.3f}, {r['avg10_minus_best_hi95']:+.3f})",
             f3(r["consistency_3"]), f"{r['per_patient_eps_single_unit']:.2f}"] for _, r in d.iterrows()]
    return table("tab:s_xai_arms", "Retrained DP configurations of the Grad-CAM comparison.",
                 ["Configuration", "Val.\\ bal.\\ acc.", "Bal.\\ acc.", "IoU", "IoU, avg.\\ 1/5/10",
                  "Avg.\\ 10 minus selected", "Consistency", "Per-patient $\\varepsilon$"], rows,
                 align="lrrrrrrr", resize=True)


def s_pareto() -> str:
    d = pd.read_csv(os.path.join(T, "week20_xai_pareto.csv"))
    rows = [[f"{r['budget']:g}", arm(r["arm"]), f"{r['per_patient_eps']:.2f}", f3(r["bal_acc_primary"]),
             f3(r["iou_best"]), f3(r["consistency_3"]), f3(r["lira_patient_auc"]), "yes" if r["pareto_optimal"] else "no"]
            for _, r in d.iterrows()]
    return table("tab:s_pareto", "Configurations within per-patient budgets and their Pareto status for balanced "
                 "accuracy, IoU and consistency.", ["Budget", "Configuration", "Per-patient $\\varepsilon$",
                                                     "Bal.\\ acc.", "IoU", "Consistency", "Patient AUC", "Pareto"],
                 rows, align="rlrrrrrl", resize=True)


def s_xai_primary() -> str:
    d = pd.read_csv(os.path.join(T, "week23_primary_xai.csv"))
    rows = [[r["mode"], scen(r["scenario"]), regime(r["regime"]), r["n_seeds"], f3(r["pointing"]), f3(r["iou15"]),
             f"{r['energy']:.4f}", f"{r['mask_area']:.4f}", f3(r["consistency"]), f3(r["primary.bal_acc"])]
            for _, r in d.iterrows()]
    return table("tab:s_xai_primary", "Grad-CAM analysis of the base-grid configurations on primary Figshare test images.",
                 ["Mode", "Partition", "Regime", "$n$", "Pointing", "IoU", "Mass in mask", "Mask area", "Consistency",
                  "Bal.\\ acc."], rows, align="lllrrrrrrr", long=True,
                 note="Table~\\ref{tab:s_xai_primary} averages over seeds on correctly classified images.")


def s_mediation_primary() -> str:
    d = pd.read_csv(os.path.join(T, "week23_primary_xai_mediation.csv"))
    rows = [[r["level"], r["metric"].replace("%", "\\%"), r["n"], f3(r["pearson_r_accuracy"]), pv(r["p_r"]),
             f3(r["b_accuracy"]), f"{r['b_sigma']:.4f}", pv(r["p_sigma"])] for _, r in d.iterrows()]
    return table("tab:s_mediation_primary", "Grad-CAM quality against balanced accuracy and noise "
                 "multiplier.", ["Level", "Metric", "Points", "$r$", "$p$", "$b$ accuracy", "$b$ $\\sigma$",
                                 "$p$ ($\\sigma$)"], rows, align="llrrrrrr")


PROB = ["p_glioma", "p_meningioma", "p_notumor", "p_pituitary"]


def primary_bal_acc(grid: str) -> tuple[float, int]:
    """Mean balanced accuracy of a grid on the primary test set, from the stored predictions."""
    d = os.path.join(RES, "screen", "recal_img")
    drop = set()
    for f in ("excluded_test.txt", "excluded_test_stem.txt"):
        drop |= {x for x in open(os.path.join(d, f)).read().split("\n") if x}
    vals = []
    for r in grid_ids([grid]):
        p = pd.read_csv(os.path.join(RES, "runs", r, "predictions.csv"))
        p = p[~p.image_id.isin(drop)]
        assert len(p) == 602, (r, len(p))
        y, q = p.y.values, p[PROB].values.argmax(1)
        vals.append(np.mean([(q[y == c] == c).mean() for c in range(4)]))
    return float(np.mean(vals)), len(vals)


def s_utility_ci() -> str:
    """Intervals behind Table 3 and Fig. 3, selected learning rates only (D160)."""
    d = pd.read_csv(os.path.join(T, "week18_tuned.csv"))
    b = pd.read_csv(os.path.join(T, "week23_primary.csv"))
    b = b[(b.scenario == "natural3") & (b.algorithm == "fedavg") & b.local_client.isna()]
    rows = []

    def base(mode, reg, lab):
        for _, r in b[(b["mode"] == mode) & (b.regime == reg)].iterrows():
            if mode == "federated" or reg == "no DP":
                rows.append([lab, f"{r['lr']:g}", f"{r['primary']:.3f} ({r['primary_lo']:.3f}, {r['primary_hi']:.3f})",
                             "--", f3(r["clean"])])
    base("central", "no DP", "Central, no DP")
    s = d[d.which == "selected"]
    full = s[s.grid == "week16_central_lr_seeds"]
    trim = s[s.grid != "week16_central_lr_seeds"]
    key = {"clip only": 1e9}
    for unit in ("record level", "patient sampling"):
        u = full[full.arm.str.startswith(unit)]
        u = u.assign(_e=[key.get(a.split(", ")[1], None) or float(a.split("eps ")[1]) for a in u.arm]).sort_values("_e", ascending=False)
        for _, r in u.iterrows():
            rows.append(["Central, " + arm(r["arm"]), f"{r['lr']:g}",
                         f"{r['primary']:.3f} ({r['primary_lo']:.3f}, {r['primary_hi']:.3f})", f3(r["clean_L4"]), f3(r["v1_clean"])])
    for _, r in trim.sort_values("arm").iterrows():
        a = r["arm"].replace(" (k_max 32 data)", "")
        a = a if ", eps" in a else a.split(", ")[0] + f", eps {CAP_EPS.get(a, 32)}"
        rows.append(["Trimmed, " + arm(a), f"{r['lr']:g}",
                     f"{r['primary']:.3f} ({r['primary_lo']:.3f}, {r['primary_hi']:.3f})", f3(r["clean_L4"]), f3(r["v1_clean"])])
    for reg, lab in (("no DP", "FedAvg, no DP"), ("eps 8", "FedAvg, $\\varepsilon=8$"),
                     ("eps 3", "FedAvg, $\\varepsilon=3$"), ("eps 1", "FedAvg, $\\varepsilon=1$")):
        base("federated", reg, lab)
    return table("tab:s_utility", "Balanced accuracy at the selected learning rates.",
                 ["Configuration", "Learning rate", "Primary (602), 95\\% CI", "Screened to L4 (741)", "Clean (747)"],
                 rows, align="lrrrr", long=True)


CAP_EPS = {"slice cap m 1, sigma 10.5125": 16}  # every other trimmed arm without a stated epsilon targets 32


def s_lira_all() -> str:
    """One table for every LiRA target of the article (D160): week23_mia_primary, week24_lira_*_matched and the
    patient-level attack of week17_mia_units on identifier stems."""
    from scipy import stats
    d = pd.read_csv(os.path.join(T, "week23_mia_primary.csv")).set_index(["regime", "variant", "metric"])
    u = pd.read_csv(os.path.join(T, "week17_mia_units.csv"))
    u = u[(u.units == "stem_fig") & (u.attack == "online") & (u.metric == "auc")].set_index("regime")
    names = {"pooled": "image, unmatched", "matched": "image, matched", "figshare": "image, Figshare"}

    def cell(r):
        return f"{r['mean']:.3f} ({r['lo']:.3f}, {r['hi']:.3f})"

    def row(lab, att, t, a, pa=None):
        return [lab, att, cell(t) if t is not None else "--", pv(t["p_vs_nominal"]) if t is not None else "--", cell(a),
                pv(a["p_vs_nominal"] if pa is None else pa)]
    rows = []
    for reg in dict.fromkeys(k[0] for k in d.index):
        lab = "FedAvg, " + regime(reg)
        for v, n in names.items():
            rows.append(row(lab, n, d.loc[(reg, v, "tpr_at_fpr_0.01")], d.loc[(reg, v, "auc")]))
        r = u.loc[reg]
        k = int(r["n_seeds"]) - 1
        se = (r["hi"] - r["lo"]) / 2 / stats.t.ppf(0.975, k)
        rows.append(row(lab, "patient", None, r, 2 * stats.t.sf(abs(r["mean"] - 0.5) / se, k)))
    keep = [("image_", "image, unmatched"), ("image_matched_", "image, matched"), ("image_figshare_", "image, Figshare")]
    for tag, lab in (("patient16", "Central, patient $\\varepsilon=16$"), ("m2", "Central, slice cap $m=2$")):
        x = pd.read_csv(os.path.join(T, f"week24_lira_{tag}_matched.csv")).set_index("metric")
        for pre, n in keep:
            rows.append(row(lab, n, x.loc[pre + "tpr_at_fpr_0.01"], x.loc[pre + "auc"]))
        rows.append(row(lab, "patient", None, x.loc["patient_online_auc"]))
    a16, n16 = primary_bal_acc("week19_patient16_targets")
    m2, nm2 = primary_bal_acc("week19_m2_targets")
    assert n16 == nm2 == 5
    return table("tab:s_lira_all", "Online LiRA against all targets.",
                 ["Target", "Attack, non-members", "TPR at 1\\% FPR (95\\% CI)", "$p$", "AUC (95\\% CI)", "$p$"], rows,
                 align="llrrrr", long=True,
                 note="Table~\\ref{tab:s_lira_all} averages five targets, and $p$ compares each mean with the nominal "
                 "0.01 for the TPR and 0.5 for the AUC. The two central targets reached mean balanced accuracies of "
                 f"{a16:.3f} at patient-level $\\varepsilon=16$, with persons as units, and {m2:.3f} with the slice cap.")


def s_aggregation() -> str:
    """Paired tests behind Table 6 (D165): week23_primary_scaffold and week27_gravpp_primary."""
    g = pd.read_csv(os.path.join(T, "week27_gravpp_primary.csv")).set_index(["partition", "regime"])
    c = pd.read_csv(os.path.join(T, "week23_primary_scaffold.csv")).set_index("config")
    names = [("iid_k10", "IID"), ("dir5.0_k10", "Dirichlet 5.0"), ("dir0.5_k10", "Dirichlet 0.5"),
             ("dir0.1_k10", "Dirichlet 0.1"), ("natural3", "Natural")]
    rows = []
    for a, n in names:
        for b, lab in (("no DP", "No DP"), ("eps 8", "$\\varepsilon=8$"), ("eps 3", "$\\varepsilon=3$")):
            x, y = c.loc[f"{a} | {b}"], g.loc[(a, b)]
            rows.append([n, lab, f"{x['primary_diff']:+.3f}", pv(x["primary_p_holm"]),
                         f"{y['primary_diff']:+.3f}", pv(y["primary_p_holm"])])
    return table("tab:s_aggregation", "Difference in balanced accuracy from FedAvg.",
                 ["Partition", "Setting", "SCAFFOLD", "$p$ Holm", "Grav++", "$p$ Holm"], rows, align="llrrrr", long=True,
                 note="Table~\\ref{tab:s_aggregation} uses paired $t$-tests over five seeds with Holm correction over the 15 "
                 "configurations of each rule.")


# The short supplement of the article (D160). The full set below stays in paper/supplement_full.
ARTICLE = [("screen", s_screen), ("utility_ci", s_utility_ci), ("holm", s_holm), ("aggregation", s_aggregation),
           ("lira_all", s_lira_all), ("xai_matched", s_xai_matched)]


SECTIONS_V2 = [("screen", s_screen), ("primary_all", s_primary_all), ("class_primary", s_class_primary),
               ("selection", s_selection), ("tuned", s_tuned), ("selection_eps", s_selection_eps), ("stem", s_stem),
               ("holm", s_holm), ("slopes_primary", s_slopes_primary), ("scaffold_primary", s_scaffold_primary),
               ("gravpp_primary", s_gravpp_primary), ("gravpp_mechanism", s_gravpp_mechanism),
               ("lira_primary", s_lira_primary), ("lira_p7", s_lira_p7), ("canary", s_canary),
               ("xai_matched", s_xai_matched), ("xai_arms", s_xai_arms), ("pareto", s_pareto),
               ("xai_primary", s_xai_primary), ("mediation_primary", s_mediation_primary)]


SECTIONS = [("ncc", s_ncc), ("full_clean", s_full_clean), ("local", s_local), ("sources", s_sources),
            ("probe", s_probe), ("eps", s_eps), ("lr", s_lr), ("h5", s_h5), ("fedprox", s_fedprox),
            ("scaffold", s_scaffold), ("wn", s_wn), ("lira", s_lira),
            ("lira_clean_only", lambda: s_lira((("week07_clean_lira", "clean test set (747 images)"),))),
            ("loss_mia", s_loss_mia),
            ("xai", s_xai), ("rand", s_rand), ("border", s_border), ("mediation", s_mediation),
            ("matched", s_matched), ("class", s_class)]


def main():
    global T, RES, METHODS_SEC, D3
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "paper", "supplement", "tables"))
    ap.add_argument("--full", action="store_true", help="every table of the archived full supplement")
    ap.add_argument("--results", default=RES, help="results folder (tables, runs, screen)")
    a = ap.parse_args()
    RES, T = a.results, os.path.join(a.results, "tables")
    METHODS_SEC, D3 = ("S13", False) if a.full else ("S1", True)
    os.makedirs(a.out, exist_ok=True)
    for name, fn in (SECTIONS + SECTIONS_V2 if a.full else ARTICLE):
        tex = fn()
        if not a.full:
            tex = re.sub(r"slice cap m (\d)", r"slice cap $m=\1$", tex)
            tex = tex.replace("Grad-CAM quality of DP configurations minus accuracy-matched controls.",
                              "Difference in Grad-CAM quality between DP configurations and accuracy-matched controls.")
            tex = three_decimals(tex)
        open(os.path.join(a.out, f"{name}.tex"), "w").write(tex)
        print(f"{name}: {tex.count(chr(10))} lines")


if __name__ == "__main__":
    main()
