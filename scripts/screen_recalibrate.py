"""Step 7.2 recalibration without rescoring (D78). CPU, seconds.

    python scripts/screen_recalibrate.py --screen results/screen --out results/screen/recal

Notebook 23 took its hard negatives from Figshare pairs with different recorded patient ids. 495 of the 11,544 pairs
join ids that differ only by a trailing letter (for example MR029209E and MR029209G, called a stem here). Those pairs
matched 15 to 45 times as often as other pairs, so they are not clean negatives. This script removes them, recomputes
the thresholds at the same false-match rate, and recomputes recall, the confusion matrix and every image's
contamination level from the scores notebook 23 stored (positives.csv, pairs.csv.gz, contamination.csv). It also
flags Figshare images whose stem crosses splits, for the sensitivity analysis of Step 7.3. Whether stems are the same
patient cannot be verified from the archive [CHECK]; the dataset author advises treating the 233 ids as distinct.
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
from src.screen.screen import LEVELS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEM = r"^(MR\d+)[A-Z]$"


def stems(pid: pd.Series) -> np.ndarray:
    return pid.fillna("").astype(str).str.replace(STEM, r"\1", regex=True).to_numpy(dtype=str)


def thresholds(neg: pd.DataFrame, fmr: float) -> dict:
    return {lv: float(np.quantile(neg[lv.lower()].values, 1 - fmr, method="higher")) for lv in LEVELS[1:]}


def assign(scores: pd.DataFrame, thr: dict, exact: np.ndarray, gate: np.ndarray | None = None) -> np.ndarray:
    """Lowest matching level per row; L3 and L4 count only where gate is true (copy in the shortlist)."""
    out = np.full(len(scores), "none", dtype=object)
    for lv in reversed(LEVELS[1:]):
        s = scores[lv.lower()].values
        ok = np.isfinite(s) & (s >= thr[lv])
        if gate is not None and lv in ("L3", "L4"):
            ok &= gate
        out[ok] = lv
    out[exact] = "L0"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--screen", default=os.path.join(ROOT, "results", "screen"))
    ap.add_argument("--splits", default=os.path.join(ROOT, "data_manifest", "splits_v1.csv"))
    ap.add_argument("--protocol", default=os.path.join(ROOT, "configs", "protocol_v2.yaml"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "screen", "recal"))
    ap.add_argument("--null", default=None,
                    help="per-image null from scripts/screen_null.py; thresholds then control the per-image "
                         "false-match rate (D80) instead of the per-pair rate (D78)")
    a = ap.parse_args(argv)
    fmr = yaml.safe_load(open(a.protocol))["screening"]["target_false_match_rate"]
    sp = pd.read_csv(a.splits, dtype={"patient_id": str})
    st = stems(sp.patient_id)
    os.makedirs(a.out, exist_ok=True)

    pr = pd.read_csv(os.path.join(a.screen, "pairs.csv.gz"))
    hn = pr[pr.hard_negative & pr.kind.str.contains("neg") & ~pr.exact]
    same = st[hn.i.values] == st[hn.j.values]
    t_old, t_new = thresholds(hn, fmr), thresholds(hn[~same], fmr)
    t_pair = dict(t_new)
    null_info = {}
    if a.null:
        nl = pd.read_csv(a.null)
        t_new = thresholds(nl, fmr)
        null_info = {"calibration": "per image", "n_null_images": int(len(nl)), "thresholds_pairwise": t_pair,
                     "thresholds_per_image_1pct": thresholds(nl, 0.01),
                     "pairwise_thresholds_per_image_rate": {lv: float((nl[lv.lower()] >= t_pair[lv]).mean())
                                                            for lv in LEVELS[1:]}}
    neg_info = {"n_hard_negatives": int(len(hn)), "n_same_stem": int(same.sum()), "thresholds_v23": t_old,
                "thresholds_recal": t_new, **null_info,
                "match_rate_at_recal": {nm: {lv: float((h[lv.lower()] >= t_new[lv]).mean()) for lv in LEVELS[1:]}
                                        for nm, h in (("same_stem", hn[same]), ("different_stem", hn[~same]))}}

    pos = pd.read_csv(os.path.join(a.screen, "positives.csv"))
    pos["assigned_recal"] = assign(pos, t_new, pos.exact.values.astype(bool), pos.in_shortlist.values.astype(bool))
    rec = []
    for lv, g in pos.groupby("true_level"):
        r = {"true_level": lv, "n": len(g), "shortlist_recall": g.in_shortlist.mean(),
             "found_v23": (g.assigned != "none").mean(), "found_recal": (g.assigned_recal != "none").mean()}
        for up in LEVELS:
            r[f"recal_found_by_{up}"] = g.assigned_recal.isin(LEVELS[:LEVELS.index(up) + 1]).mean()
        rec.append(r)
    rec = pd.DataFrame(rec)
    rec.to_csv(os.path.join(a.out, "recall.csv"), index=False, float_format="%.4f")
    conf = pd.crosstab(pos.true_level, pos.assigned_recal).reindex(index=LEVELS, columns=LEVELS + ["none"],
                                                                   fill_value=0)
    conf.to_csv(os.path.join(a.out, "confusion.csv"))

    con = pd.read_csv(os.path.join(a.screen, "contamination.csv"))
    if not (con.image_id.values == sp.image_id.values).all():
        raise ValueError("contamination.csv is not aligned with the splits file")
    con["level_v23"] = con.level
    con["level"] = assign(con, t_new, con.exact_cross_split.values.astype(bool))
    fig = (sp.source == "figshare").values
    cross = pd.Series(sp.split.values[fig]).groupby(st[fig]).nunique()
    con["stem"] = np.where(fig, st, "")
    con["stem_crosses_splits"] = fig & pd.Series(st).isin(cross[cross > 1].index).values
    con.to_csv(os.path.join(a.out, "contamination.csv"), index=False, float_format="%.5f")
    te = con.split == "test"                                         # exclusion lists for scripts/mia_matched.py
    open(os.path.join(a.out, "excluded_test.txt"), "w").write(
        "\n".join(con.image_id[te & (con.level != "none")]) + "\n")
    open(os.path.join(a.out, "excluded_test_stem.txt"), "w").write(
        "\n".join(con.image_id[te & ((con.level != "none") | con.stem_crosses_splits)]) + "\n")

    prof = {}
    for s_ in ("test", "val", "train"):
        g = con[con.split == s_]
        prof[s_] = {"n": int(len(g)),
                    **{f"up_to_{lv}": int(g.level.isin(LEVELS[:k + 1]).sum()) for k, lv in enumerate(LEVELS)},
                    "v23_up_to_L4": int((g.level_v23 != "none").sum()),
                    "stem_crosses_splits": int(g.stem_crosses_splits.sum()),
                    "matched_or_stem": int(((g.level != "none") | g.stem_crosses_splits).sum())}
    summ = {**neg_info, "recall": rec.to_dict("records"), "contamination": prof,
            "stems": {"figshare_ids": int(sp.patient_id[fig].nunique()), "stems": int(len(cross)),
                      "stems_with_several_ids": int((pd.Series(sp.patient_id[fig].values).groupby(st[fig]).nunique()
                                                     > 1).sum()),
                      "stems_crossing_splits": int((cross > 1).sum())}}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)
    md = ["| Level | Threshold (notebook 23) | Per pair, stems removed | Used |", "|---|---|---|---|"]
    md += [f"| {lv} | {t_old[lv]:.4f} | {t_pair[lv]:.4f} | {t_new[lv]:.4f} |" for lv in LEVELS[1:]]
    if a.null:
        md += ["", f"Used = per-image false-match rate {fmr:g} on {null_info['n_null_images']} Figshare images "
                   "(scripts/screen_null.py). Per-image rate of the per-pair thresholds: "
               + ", ".join(f"{k} {v:.4f}" for k, v in null_info["pairwise_thresholds_per_image_rate"].items())
               + ". Per-image 1% thresholds: "
               + ", ".join(f"{k} {v:.4f}" for k, v in null_info["thresholds_per_image_1pct"].items()) + "."]
    md += ["", f"Hard negatives {len(hn)}, of which {int(same.sum())} share a stem and are removed.", "",
           "| True level | Shortlist recall | Found (notebook 23) | Found (recalibrated) |", "|---|---|---|---|"]
    md += [f"| {r.true_level} | {r.shortlist_recall:.3f} | {r.found_v23:.3f} | {r.found_recal:.3f} |"
           for _, r in rec.iterrows()]
    md += ["", "| Split | n | " + " | ".join(f"up to {lv}" for lv in LEVELS) + " | stem crosses splits | either |",
           "|---|---|" + "---|" * (len(LEVELS) + 2)]
    md += [f"| {s_} | {p['n']} | " + " | ".join(str(p[f'up_to_{lv}']) for lv in LEVELS)
           + f" | {p['stem_crosses_splits']} | {p['matched_or_stem']} |" for s_, p in prof.items()]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    return summ


if __name__ == "__main__":
    main()
