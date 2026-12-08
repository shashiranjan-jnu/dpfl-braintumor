"""Step 7.6 LiRA for the Phase 7 targets (D85). CPU only, needs logits.npz of targets and shadows.

    python scripts/lira_v2.py --targets week19_patient16_targets --shadows week19_patient16_shadows \
        --out results/tables/week19_lira_patient16

Same statistic, fit and scores as scripts/mia_tables.py (online LiRA, 16 shadows). Shadow membership is recomputed
with the units the shadows were trained on: person units (D81) when the grid sets data.units, else v1 units, and
the k_max trim list when it sets data.train_drop. Members are the target's training images, non-members the test
images of the primary clean set (D81, D82: no screened match and no stem crossing splits). Reported per target:
  image level   AUC and TPR at 1% FPR, all members against primary non-members, and Figshare only
  patient level person units with a Figshare image, entirely in train (members) or entirely in test and in the
                primary set (non-members); online sum and offline mean of the image scores; AUC and TPR at 10% FPR
Seed means with t-based 95% intervals; a one-sample t-test of the image-level TPR against 0.01.
With --matched (D99) the image-level attacks are repeated with non-members reweighted to the members' (source, class)
mix, as scripts/mia_matched.py does for the earlier targets, and Figshare only reweighted by class.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import yaml
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.mia_matched import matched_weights, weighted_summary  # noqa: E402
from scripts.mia_tables import lira_fit, lira_scores, load_phi, t_ci  # noqa: E402
from scripts.mia_units import unit_scores  # noqa: E402
from scripts.run_grid import expand  # noqa: E402
from src.attacks.mia import attack_summary  # noqa: E402
from src.data.data import person_units, shadow_members  # noqa: E402
from src.run import resolve, run_id  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def configs(grids_dir: str, name: str) -> list[dict]:
    return [resolve(c) for c in expand(yaml.safe_load(open(os.path.join(grids_dir, f"{name}.yaml"))))]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--splits", default=os.path.join(ROOT, "data_manifest", "splits_v1.csv"))
    ap.add_argument("--grids-dir", default=os.path.join(ROOT, "configs", "grids"))
    ap.add_argument("--targets", required=True)
    ap.add_argument("--shadows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--matched", action="store_true",
                    help="also report image-level attacks with composition-matched non-members (D99)")
    a = ap.parse_args(argv)
    sp = pd.read_csv(a.splits, dtype={"patient_id": str})
    y = sp.label_id.values.astype(int)
    tcfg, scfg = configs(a.grids_dir, a.targets), configs(a.grids_dir, a.shadows)
    if scfg[0]["data"].get("units") == "person":
        sp_units = sp.assign(unit=person_units(sp))
    else:
        sp_units = sp
    pu = person_units(sp)
    drop = np.zeros(len(sp), bool)
    if tcfg[0]["data"].get("train_drop"):
        f = tcfg[0]["data"]["train_drop"]
        drop = sp.image_id.isin(set(pd.read_csv(f if os.path.isabs(f) else os.path.join(ROOT, f)).image_id)).values

    sh_phi, sh_in = [], []
    for c in scfg:
        p = load_phi(a.results, run_id(c), y)
        if p is not None:
            sh_phi.append(p)
            sh_in.append(shadow_members(sp_units, c["data"]["shadow"]["seed"], c["data"]["shadow"]["frac"]) & ~drop)
    if len(sh_phi) < 4:
        raise SystemExit(f"only {len(sh_phi)} shadows with logits")
    fit = lira_fit(np.stack(sh_phi), np.stack(sh_in))

    con = pd.read_csv(os.path.join(a.results, "screen", "recal_img", "contamination.csv"))
    primary = con.split.eq("test").values & con.level.eq("none").values & ~con.stem_crosses_splits.astype(bool).values
    member = (sp.split.values == "train") & ~drop
    fig = sp.source.values == "figshare"
    strata = np.array([f"{s_}:{c_}" for s_, c_ in zip(sp.source.values, y)])
    df_u = pd.DataFrame({"u": pu, "s": sp.split.values, "prim": primary, "fig": fig})
    g = df_u.groupby("u")
    mem_u = g.s.agg(lambda s: set(s) == {"train"}) & g.fig.any()
    non_u = g.s.agg(lambda s: set(s) == {"test"}) & g.prim.all() & g.fig.any()
    mem_u, non_u = mem_u[mem_u].index.values, non_u[non_u].index.values

    recs = []
    for c in tcfg:
        rid = run_id(c)
        tp = load_phi(a.results, rid, y)
        if tp is None:
            print("missing logits", rid)
            continue
        on, off, valid = lira_scores(tp, fit)
        m, n = member & valid, primary & valid
        rec = {"seed": c["train"]["seed"], "run_id": rid, "n_shadows": len(sh_phi)}
        for tag, mm, nn in (("image", m, n), ("image_figshare", m & fig, n & fig)):
            s = weighted_summary(on[mm], on[nn])
            rec.update({f"{tag}_auc": s["auc"], f"{tag}_tpr_at_fpr_0.01": s["tpr_at_fpr_0.01"],
                        f"{tag}_n_mem": s["n_mem"], f"{tag}_n_non": s["n_non"]})
            if a.matched:
                # D99: non-members reweighted to the members' (source, class) mix, as scripts/mia_matched.py
                keep, w = matched_weights(strata[mm], strata[nn])
                s = weighted_summary(on[mm][keep], on[nn], w)
                rec.update({f"{tag}_matched_auc": s["auc"], f"{tag}_matched_tpr_at_fpr_0.01": s["tpr_at_fpr_0.01"],
                            f"{tag}_matched_ess_non": s["ess_non"]})
        for name, sc, agg in (("online", on, np.sum), ("offline", off, np.mean)):
            s = attack_summary(unit_scores(sc, pu, valid & ~drop, mem_u, agg),
                               unit_scores(sc, pu, valid, non_u, agg))
            rec.update({f"patient_{name}_auc": s["auc"], f"patient_{name}_tpr_at_fpr_0.1": s["tpr_at_fpr_0.1"],
                        "patient_n_mem": s["n_members"], "patient_n_non": s["n_nonmembers"]})
        recs.append(rec)
    df = pd.DataFrame(recs)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    df.to_csv(a.out + "_per_run.csv", index=False)
    rows = []
    for col in [c for c in df.columns if c.endswith(("_auc", "_tpr_at_fpr_0.01", "_tpr_at_fpr_0.1"))]:
        mean, lo, hi = t_ci(df[col].values)
        nominal = 0.5 if col.endswith("auc") else (0.01 if col.endswith("0.01") else 0.1)
        p = stats.ttest_1samp(df[col].values, nominal).pvalue if len(df) > 1 else np.nan
        rows.append({"metric": col, "n_seeds": len(df), "mean": mean, "lo": lo, "hi": hi, "nominal": nominal,
                     "p_vs_nominal": p})
    s = pd.DataFrame(rows)
    s.to_csv(a.out + ".csv", index=False)
    lines = [f"Targets {a.targets}, shadows {a.shadows} ({len(sh_phi)} with logits). Image level: "
             f"{int(df.image_n_mem.iloc[0]) if len(df) else 0} members, {int(df.image_n_non.iloc[0]) if len(df) else 0} "
             f"primary non-members. Patient level: {len(mem_u)} member and {len(non_u)} non-member persons with a "
             "Figshare image.", "", "| Metric | n | Mean (95% CI) | Nominal | p vs nominal |", "|---|---|---|---|---|"]
    lines += [f"| {r.metric} | {r.n_seeds} | {r['mean']:.4f} ({r.lo:.4f} to {r.hi:.4f}) | {r.nominal:g} | "
              f"{r.p_vs_nominal:.3g} |" for _, r in s.iterrows()]
    open(a.out + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return s


if __name__ == "__main__":
    main()
