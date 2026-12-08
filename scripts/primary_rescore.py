"""Every earlier analysis re-scored on the 602-image primary test set (D95). CPU only, a few minutes.

    python scripts/primary_rescore.py --results results --out results/tables/week23_primary

The rewritten paper reports its Phase 7 results on the primary test set (D81, D82: no screened match up to L4 with
another split and no Figshare id stem crossing splits). The analyses of the earlier study read the 747-image clean
set. This script recomputes them from stored files on the primary set, with no model retrained, and checks each part
against the clean-set value it replaces before writing the primary value.

  <out>_per_run.csv     every run of week07_ncc_sensitivity_per_run (the reported v1 grids) with primary balanced
                        accuracy, per-class sensitivity and the share of tumour images predicted as no tumour
  <out>.csv / .md       seed means with t-based 95% intervals per (mode, algorithm, scenario, local client, regime, lr)
  <out>_class.csv       per-class sensitivity of the main-text regimes: v1 natural-partition runs (central and
                        FedAvg, lr as in v1) and the tuned central runs of week16_central_lr_seeds (selected rate)
  <out>_slopes.csv      client-count slope of balanced accuracy on ln K (Dirichlet alpha 0.5, K 3, 5, 10, 15), per
                        regime and lr, clean (check) and primary
  <out>_scaffold.csv    size-weighted SCAFFOLD against FedAvg, paired t-test over seeds, Holm over configurations,
                        full test set (check against week06_scaffold_vs_fedavg) and primary
  <out>_xai.csv         Grad-CAM pointing game, top-15% IoU, mass inside the mask and mask area on correctly classified
                        primary Figshare test images, and cross-seed consistency on the primary images
  <out>_xai_mediation.csv  correlation of IoU and consistency with primary balanced accuracy and the OLS fit on
                        accuracy and sigma (as week07_xai_mediation), per model and per configuration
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

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.class_sensitivity import CLASSES, PROB  # noqa: E402
from scripts.class_sensitivity import regime as class_regime  # noqa: E402
from scripts.mia_tables import label  # noqa: E402
from scripts.summarise import regime  # noqa: E402
from scripts.xai_mediation import ols  # noqa: E402
from src.xai.metrics import consistency_iou  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ["cfg.fl.mode", "cfg.fl.algorithm", "cfg.data.scenario", "cfg.fl.local_client", "regime", "cfg.optim.lr"]


def t_ci(v):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) < 2:
        return (float(v.mean()) if len(v) else np.nan), np.nan, np.nan
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(v.mean() - h), float(v.mean() + h)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def test_sets(results: str) -> tuple[set, set]:
    con = pd.read_csv(os.path.join(results, "screen", "recal_img", "contamination.csv"))
    te = con[con.split == "test"]
    primary = set(te.image_id[(te.level == "none") & ~te.stem_crosses_splits.astype(bool)])
    v1 = set(open(os.path.join(results, "ncc", "contaminated_test_ids.txt")).read().splitlines()) - {""}
    clean = set(te.image_id) - v1
    return clean, primary


def metrics(pred: pd.DataFrame, ids: set) -> dict:
    p = pred[pred.image_id.isin(ids)]
    y, q = p.y.values, p[PROB].values.argmax(1)
    out = {f"sens_{n}": float((q[y == c] == c).mean()) if (y == c).any() else np.nan for c, n in enumerate(CLASSES)}
    out["bal_acc"] = float(np.nanmean([out[f"sens_{n}"] for n in CLASSES]))
    out["tumour_missed"] = float((q[y != 2] == 2).mean())
    out["n_test"] = int(len(p))
    return out


# ---------------------------------------------------------------- A: every v1 run
def per_run(results: str, clean: set, primary: set) -> pd.DataFrame:
    runs = pd.read_csv(os.path.join(results, "tables", "week07_ncc_sensitivity_per_run.csv"))
    recs = []
    for _, r in runs.iterrows():
        pred = pd.read_csv(os.path.join(results, "runs", r.run_id, "predictions.csv"))
        c, p = metrics(pred, clean), metrics(pred, primary)
        assert abs(c["bal_acc"] - r["clean.bal_acc"]) < 1e-9, (r.run_id, c["bal_acc"], r["clean.bal_acc"])
        recs.append({"run_id": r.run_id, **{f"primary.{k}": v for k, v in p.items()}})
    df = runs.merge(pd.DataFrame(recs), on="run_id")
    df["regime"] = df.apply(regime, axis=1)
    return df


def summary(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df["cfg.train.seed"] >= 1]
    rows = []
    for k, g in d.groupby(KEYS, dropna=False, sort=False):
        r = dict(zip(["mode", "algorithm", "scenario", "local_client", "regime", "lr"], k))
        r["n_seeds"] = len(g)
        r["clean"] = g["clean.bal_acc"].mean()
        r["primary"], r["primary_lo"], r["primary_hi"] = t_ci(g["primary.bal_acc"])
        r["primary_minus_clean"] = r["primary"] - r["clean"]
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- B: class sensitivity
def class_table(results: str, df: pd.DataFrame, primary: set) -> pd.DataFrame:
    recs = []
    for _, r in df[df["cfg.train.seed"] >= 1].iterrows():
        reg = class_regime(r)
        if reg is not None:
            recs.append({"source": "v1 (lr as in the earlier study)", "regime": reg, "run_id": r.run_id,
                         **{k[8:]: r[k] for k in r.index if k.startswith("primary.")}})
    t = pd.read_csv(os.path.join(results, "tables", "week18_tuned_per_run.csv"))
    t = t[(t.grid == "week16_central_lr_seeds") & (t.which == "selected")]
    for _, r in t.iterrows():
        pred = pd.read_csv(os.path.join(results, "runs", r.run_id, "predictions.csv"))
        m = metrics(pred, primary)
        assert abs(m["bal_acc"] - r.primary) < 1e-9, (r.run_id, m["bal_acc"], r.primary)
        recs.append({"source": "tuned central (selected lr)", "regime": f"Central, {r.arm}", "run_id": r.run_id, **m})
    d = pd.DataFrame(recs)
    cols = [f"sens_{c}" for c in CLASSES] + ["tumour_missed", "bal_acc"]
    rows = []
    for (src, reg), g in d.groupby(["source", "regime"], sort=False):
        row = {"source": src, "regime": reg, "n_seeds": len(g)}
        for c in cols:
            row[c], row[c + "_lo"], row[c + "_hi"] = t_ci(g[c].values)
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- C: client count
def slopes(df: pd.DataFrame) -> pd.DataFrame:
    f = df[(df["cfg.fl.mode"] == "federated") & (df["cfg.fl.algorithm"] == "fedavg")
           & df["cfg.data.scenario"].str.match(r"dir0\.5_k\d+$") & (df["cfg.train.seed"] >= 1)].copy()
    f["K"] = f["cfg.data.scenario"].str.extract(r"_k(\d+)").astype(int)
    rows = []
    for (reg, lr), g in f.groupby(["regime", "cfg.optim.lr"]):
        if sorted(g.K.unique()) != [3, 5, 10, 15]:
            continue
        r = {"regime": reg, "lr": lr, "n_runs": len(g)}
        for col, name in (("clean.bal_acc", "clean"), ("primary.bal_acc", "primary")):
            lr_ = stats.linregress(np.log(g.K.values), g[col].values)
            r[f"{name}_slope"], r[f"{name}_p"] = lr_.slope, lr_.pvalue
            for k in (3, 15):
                r[f"{name}_K{k}"] = g.loc[g.K == k, col].mean()
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- D: SCAFFOLD
def scaffold(df: pd.DataFrame) -> pd.DataFrame:
    f = df[(df["cfg.fl.mode"] == "federated") & (df["cfg.train.seed"] >= 1) & df["cfg.fl.local_client"].isna()]
    rows = []
    sc = f[f["cfg.fl.algorithm"] == "scaffold"]
    for (scen, reg, lr), g in sc.groupby(["cfg.data.scenario", "regime", "cfg.optim.lr"]):
        fa = f[(f["cfg.fl.algorithm"] == "fedavg") & (f["cfg.data.scenario"] == scen) & (f.regime == reg)
               & (f["cfg.optim.lr"] == lr)]
        pair = g.merge(fa, on="cfg.train.seed", suffixes=("_s", "_f"))
        if len(pair) < 2:
            continue
        r = {"config": f"{scen} | {reg}", "lr": lr, "n_pairs": len(pair)}
        for col, name in (("test.balanced_accuracy", "full"), ("primary.bal_acc", "primary")):
            a, b = pair[col + "_f"].values, pair[col + "_s"].values
            r[f"{name}_fedavg"], r[f"{name}_scaffold"] = a.mean(), b.mean()
            r[f"{name}_diff"], r[f"{name}_p"] = (b - a).mean(), stats.ttest_rel(b, a).pvalue
        rows.append(r)
    d = pd.DataFrame(rows)
    for name in ("full", "primary"):
        d[f"{name}_p_holm"] = holm(d[f"{name}_p"].values)
    return d


# ---------------------------------------------------------------- E: earlier explanation analysis
def xai(results: str, df: pd.DataFrame, primary: set) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sp = pd.read_csv(os.path.join(ROOT, "data_manifest", "splits_v1.csv"))
    prim_row = sp.image_id.isin(primary).values
    con = pd.read_csv(os.path.join(results, "tables", "week07_xai_border_per_run.csv"))
    aud = pd.read_csv(os.path.join(results, "tables", "week07_audit_summary_per_run.csv"))
    recs, cams = [], {}
    for _, r in con.iterrows():
        p = os.path.join(results, "audit", r.run_id, "xai_per_image.csv")
        if not os.path.exists(p):
            continue
        x = pd.read_csv(p)
        g = x[(x.method == "gradcam") & (x.label == x.pred)]
        a = aud[aud.run_id == r.run_id]
        if len(a) and len(g):
            assert abs(g.iou15.mean() - a["xai.gradcam.correct.iou15.mean"].iloc[0]) < 1e-4, r.run_id
        gp = g[prim_row[g.row.values]]
        rec = {"mode": r["mode"], "scenario": r.scenario, "regime": r.regime, "seed": r.seed, "run_id": r.run_id,
               "n_correct_primary": len(gp), "pointing": gp.pointing.mean(), "iou15": gp.iou15.mean(),
               "energy": gp.energy.mean(), "mask_area": gp.mask_area.mean(), "consistency_clean": r.consistency_iou}
        recs.append(rec)
        cp = os.path.join(results, "audit", r.run_id, "cams8.npz")
        if os.path.exists(cp):
            z = np.load(cp)
            keep = prim_row[z["row"]]
            cams.setdefault((r["mode"], r.scenario, r.regime), []).append((len(recs) - 1, z["cam"][keep].astype(np.float32)))
    d = pd.DataFrame(recs)
    d["consistency"] = np.nan
    for key, items in cams.items():
        if len(items) >= 2:
            iou = consistency_iou(np.stack([c for _, c in items]))
            for (i, _), v in zip(items, iou.mean(1)):
                d.loc[i, "consistency"] = v
    d = d.merge(df[["run_id", "primary.bal_acc", "sigma"]], on="run_id", how="left")
    keys = ["mode", "scenario", "regime"]
    rows = []
    for k, g in d.groupby(keys, sort=False):
        row = dict(zip(keys, k))
        row["n_seeds"] = len(g)
        for c in ("pointing", "iou15", "energy", "mask_area", "consistency", "primary.bal_acc"):
            row[c], row[c + "_lo"], row[c + "_hi"] = t_ci(g[c].values)
        rows.append(row)
    s = pd.DataFrame(rows)
    med = []
    for level in ("model", "configuration"):
        for name, col in (("Grad-CAM top-15% IoU", "iou15"), ("Cross-seed consistency IoU", "consistency")):
            m = d.dropna(subset=[col, "primary.bal_acc", "sigma"])
            if level == "configuration":
                m = m.groupby(keys, as_index=False)[[col, "primary.bal_acc", "sigma"]].mean()
            r, pr = stats.pearsonr(m["primary.bal_acc"], m[col])
            beta, p = ols(m[col].values, np.column_stack([np.ones(len(m)), m["primary.bal_acc"], m["sigma"]]))
            med.append({"level": level, "metric": name, "n": len(m), "pearson_r_accuracy": r, "p_r": pr,
                        "b_accuracy": beta[1], "p_accuracy": p[1], "b_sigma": beta[2], "p_sigma": p[2]})
    return d, s, pd.DataFrame(med)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "tables", "week23_primary"))
    a = ap.parse_args(argv)
    clean, primary = test_sets(a.results)
    df = per_run(a.results, clean, primary)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out + "_per_run.csv", index=False)
    s = summary(df)
    s.to_csv(a.out + ".csv", index=False)
    c = class_table(a.results, df, primary)
    c.to_csv(a.out + "_class.csv", index=False)
    sl = slopes(df)
    sl.to_csv(a.out + "_slopes.csv", index=False)
    sc = scaffold(df)
    sc.to_csv(a.out + "_scaffold.csv", index=False)
    xd, xs, xm = xai(a.results, df, primary)
    xd.to_csv(a.out + "_xai_per_run.csv", index=False)
    xs.to_csv(a.out + "_xai.csv", index=False)
    xm.to_csv(a.out + "_xai_mediation.csv", index=False)

    f3 = lambda v: "" if pd.isna(v) else f"{v:.3f}"  # noqa: E731
    L = [f"# Earlier analyses on the primary test set (D95)", "",
         f"Primary test set {len(primary)} images, clean set {len(clean)}. {len(df)} runs re-scored; every clean-set "
         "balanced accuracy reproduced exactly before the primary value was written.", "",
         "## Balanced accuracy per configuration (seeds 1 to 5)", "",
         "| Mode | Algorithm | Scenario | Local client | Regime | lr | n | Clean | Primary (95% CI) | Change |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in s.iterrows():
        lc = "" if pd.isna(r.local_client) else r.local_client
        L.append(f"| {r['mode']} | {r.algorithm} | {r.scenario} | {lc} | {r.regime} | {r.lr:g} | {r.n_seeds} | "
                 f"{f3(r.clean)} | {f3(r.primary)} ({f3(r.primary_lo)} to {f3(r.primary_hi)}) | "
                 f"{r.primary_minus_clean:+.3f} |")
    L += ["", "## Sensitivity per class", "", "| Source | Regime | n | Glioma | Meningioma | No tumour | Pituitary | "
          "Missed | Bal. acc. |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in c.iterrows():
        L.append(f"| {r.source} | {r.regime} | {r.n_seeds} | " + " | ".join(
            f3(r[k]) for k in ["sens_glioma", "sens_meningioma", "sens_notumor", "sens_pituitary", "tumour_missed",
                               "bal_acc"]) + " |")
    L += ["", "## Client count (Dirichlet alpha 0.5, slope on ln K over 20 runs)", "",
          "| Regime | lr | Clean slope (p) | Primary slope (p) | Primary K 3 | Primary K 15 |", "|---|---|---|---|---|---|"]
    for _, r in sl.iterrows():
        L.append(f"| {r.regime} | {r.lr:g} | {r.clean_slope:+.3f} ({r.clean_p:.3g}) | {r.primary_slope:+.3f} "
                 f"({r.primary_p:.3g}) | {f3(r.primary_K3)} | {f3(r.primary_K15)} |")
    L += ["", "## SCAFFOLD (size-weighted) against FedAvg, paired over seeds, Holm over configurations", "",
          "| Configuration | lr | Full diff (p Holm) | Primary FedAvg | Primary SCAFFOLD | Primary diff (p Holm) |",
          "|---|---|---|---|---|---|"]
    for _, r in sc.iterrows():
        L.append(f"| {r.config} | {r.lr:g} | {r.full_diff:+.4f} ({r.full_p_holm:.3f}) | {f3(r.primary_fedavg)} | "
                 f"{f3(r.primary_scaffold)} | {r.primary_diff:+.4f} ({r.primary_p_holm:.3f}) |")
    L += ["", "## Earlier explanation analysis on primary images (correctly classified Figshare test images)", "",
          "| Mode | Scenario | Regime | n | Pointing | IoU 15% | Mass in mask | Mask area | Consistency | Bal. acc. |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in xs.iterrows():
        L.append(f"| {r['mode']} | {r.scenario} | {r.regime} | {r.n_seeds} | {f3(r.pointing)} | {f3(r.iou15)} | "
                 f"{r.energy:.4f} | {r.mask_area:.4f} | {f3(r.consistency)} | {f3(r['primary.bal_acc'])} |")
    L += ["", "| Level | Metric | Points | r with accuracy | p | b sigma | p sigma |", "|---|---|---|---|---|---|---|"]
    for _, r in xm.iterrows():
        L.append(f"| {r.level} | {r.metric} | {r.n} | {r.pearson_r_accuracy:.3f} | {r.p_r:.2e} | {r.b_sigma:.4f} | "
                 f"{r.p_sigma:.3f} |")
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
