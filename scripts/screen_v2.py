"""Step 7.2: augmentation-invariant screening L0 to L4 (D76). CPU, about 1 to 2 hours on Kaggle.

    python scripts/screen_v2.py --data-dir DATA --out results/screen

Uses src/screen/screen.py and the screening block of configs/protocol_v2.yaml. Five parts.

1. Candidate pairs. Each image's k_other most similar images in other splits (contamination), k_same in its own
   split (patient units, Step 7.3) and, for every Figshare image, its k_neg most similar Figshare images of another
   patient (hard negatives), all by D4-averaged ResNet-18 features. Every candidate pair is scored at L1 to L4.
2. Thresholds. For each level, the (1 - 0.001) quantile of the hard-negative scores, so that 0.1% of the hard
   negatives match. L1 and L2 are also applied to all pairs; the thresholds stay those of the hard negatives.
3. Recall. For each level, n_pos source images (seeded draw) are copied with that level's transformation family.
   A copy counts as found at level l when its source matches it at some level up to l; at L3 and L4 the source
   must also be in the copy's shortlist of k_other images (shortlist recall reported). Confusion matrix of true
   against assigned level (lowest matching level), and runtime per level.
4. Contamination. Every image's lowest level of a match with an image of another split, the best match per level,
   and the v1 flag (results/ncc/contaminated_test_ids.txt).
5. Outputs in --out: thresholds.json, recall.csv, confusion.csv, positives.csv, contamination.csv (one row per
   image), pairs.csv.gz (every scored pair), summary.json, summary.md, matches_L3_L4.png.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.data import find_file  # noqa: E402
from src.screen.screen import (LEVELS, Search, features, make_copy, pair_scores_l12, rank_normalise,  # noqa: E402
                               sha1_keys, shortlist, to64, best_match)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(data_dir: str):
    d = np.load(find_file(data_dir, "brain_mri_curated_v1.npz"))
    sp = pd.read_csv(find_file(data_dir, "splits_v1.csv"), dtype={"patient_id": str})
    if not (d["image_ids"].astype(str) == sp.image_id.astype(str).values).all():
        raise ValueError("Archive rows are not aligned with splits_v1.csv")
    return d["images"], sp


def score_pairs(pairs: np.ndarray, x64: np.ndarray, r64: np.ndarray, S: Search, timer: dict) -> pd.DataFrame:
    """L1 to L4 scores of unordered pairs (i < j); the query is i and its candidates are its partners."""
    out = {k: np.zeros(len(pairs), np.float32) for k in ("l1", "l2", "l3", "l3_rank")}
    order = np.argsort(pairs[:, 0], kind="stable")
    p = pairs[order]
    starts = np.r_[0, np.flatnonzero(np.diff(p[:, 0])) + 1, len(p)]
    bounds = []
    for a, b in zip(starts[:-1], starts[1:]):                      # at most 32 candidates per call (memory)
        bounds += [(c, min(c + 32, b)) for c in range(a, b, 32)]
    for a, b in bounds:
        i, js = p[a, 0], p[a:b, 1]
        t = time.time()
        r = S.scores(x64[i], x64[js])
        timer["L3"] += time.time() - t
        t = time.time()
        rr = S.scores(r64[i], r64[js])
        timer["L4"] += time.time() - t
        sel = order[a:b]
        out["l1"][sel], out["l2"][sel], out["l3"][sel], out["l3_rank"][sel] = r["l1"], r["l2"], r["l3"], rr["l3"]
    df = pd.DataFrame({"i": pairs[:, 0], "j": pairs[:, 1], **out})
    df["l4"] = np.maximum(df.l3.values, df.l3_rank.values)
    return df


def level_of(row_scores: dict, thr: dict, exact: bool) -> str:
    """Lowest level that matches, or 'none'."""
    if exact:
        return "L0"
    for lv in LEVELS[1:]:
        s = row_scores.get(lv.lower())
        if s is not None and np.isfinite(s) and s >= thr[lv]:
            return lv
    return "none"


def montage(rows: pd.DataFrame, x: np.ndarray, sp: pd.DataFrame, path: str, n: int = 12) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = rows.head(n)
    if rows.empty:
        return
    fig, ax = plt.subplots(2, len(rows), figsize=(2.0 * len(rows), 4.6), squeeze=False)
    for k, r in enumerate(rows.itertuples()):
        for row, idx in enumerate((r.i, r.j)):
            ax[row, k].imshow(x[idx], cmap="gray")
            ax[row, k].axis("off")
            ax[row, k].set_title(f"{sp.split.values[idx]} {sp.source.values[idx][:4]} {sp.label.values[idx][:4]}"
                                 + (f"\n{r.level} {r.score:.3f}" if row == 0 else ""), fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--protocol", default=os.path.join(ROOT, "configs", "protocol_v2.yaml"))
    ap.add_argument("--v1-contaminated", default=os.path.join(ROOT, "results", "ncc", "contaminated_test_ids.txt"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "screen"))
    ap.add_argument("--backbone", default=None, help="override the protocol (tests use 'pixels')")
    ap.add_argument("--n-pos", type=int, default=None, help="override positives per level (tests)")
    a = ap.parse_args(argv)
    prm = yaml.safe_load(open(a.protocol))["screening"]
    sl = prm["shortlist"]
    backbone = a.backbone or sl["backbone"]
    n_pos = a.n_pos or prm["synthetic_positives_per_level"]
    fmr = prm["target_false_match_rate"]
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    os.makedirs(a.out, exist_ok=True)
    timer = {k: 0.0 for k in ("features", "shortlist", "L0", "L1", "L2", "L3", "L4")}

    x, sp = load(a.data_dir)
    n = len(sp)
    split, src = sp.split.to_numpy(dtype=str), sp.source.to_numpy(dtype=str)
    pid = sp.patient_id.fillna("").to_numpy(dtype=str)
    ids = sp.image_id.to_numpy(dtype=str)
    fig = src == "figshare"
    x64 = to64(x)
    r64 = rank_normalise(x64, prm["L4_matcher"]["blur"], prm["L4_matcher"]["background"])
    S = Search(rotations=tuple(range(-prm["L3_search"]["rotation_deg"], prm["L3_search"]["rotation_deg"] + 1,
                                     prm["L3_search"]["rotation_step_deg"])),
               zoom_lo=prm["L3_search"]["zoom"][0], zoom_hi=prm["L3_search"]["zoom"][1],
               zoom_step=prm["L3_search"]["zoom_step"], max_shift=prm["L3_search"]["max_shift_px"])
    print(f"{n} images; search: {len(S.rotations)} rotations x {len(S.zooms)} zooms x 8 (D4) = {S.n_variants} "
          f"variants, shifts up to {S.max_shift} px; backbone {backbone}; {torch.get_num_threads()} threads")

    # ---- 1. candidate pairs ----
    t = time.time()
    f = features(x, backbone)
    timer["features"] = time.time() - t
    t = time.time()
    other = shortlist(f, f, sl["k_other"], lambda r: split[r, None] != split[None, :])
    same = shortlist(f, f, sl["k_same"], lambda r: (split[r, None] == split[None, :]) & (r[:, None] != np.arange(n)))
    neg_ok = lambda r: fig[r, None] & fig[None, :] & (pid[r, None] != pid[None, :]) & (pid[None, :] != "")  # noqa
    neg = shortlist(f, f, sl["k_neg"], neg_ok)
    neg[~fig] = -1
    timer["shortlist"] = time.time() - t
    cand = []
    for kind, L in (("other", other), ("same", same), ("neg", neg)):
        ii, kk = np.nonzero(L >= 0)
        cand.append(pd.DataFrame({"i": ii, "j": L[ii, kk], "kind": kind}))
    cand = pd.concat(cand)
    lo, hi = np.minimum(cand.i, cand.j), np.maximum(cand.i, cand.j)
    cand = pd.DataFrame({"i": lo, "j": hi, "kind": cand.kind.values})
    kinds = cand.groupby(["i", "j"]).kind.agg(lambda s: "+".join(sorted(set(s)))).reset_index()
    print(f"candidate pairs: {len(kinds)} (other {np.sum(other >= 0)}, same {np.sum(same >= 0)}, "
          f"negatives {np.sum(neg >= 0)})")
    pairs = score_pairs(kinds[["i", "j"]].values, x64, r64, S, timer)
    pairs["kind"] = kinds.kind.values
    keys = sha1_keys(x)
    pairs["exact"] = keys[pairs.i] == keys[pairs.j]
    pairs["cross_split"] = split[pairs.i] != split[pairs.j]
    pairs["hard_negative"] = (fig[pairs.i] & fig[pairs.j] & (pid[pairs.i] != pid[pairs.j])
                              & (pid[pairs.i] != "") & (pid[pairs.j] != ""))

    # ---- 2. thresholds from hard negatives ----
    hn = pairs[pairs.hard_negative & pairs.kind.str.contains("neg") & ~pairs.exact]   # an exact copy is not a negative
    top = hn.sort_values("l4", ascending=False).head(20)
    top.assign(id_i=ids[top.i], id_j=ids[top.j]).to_csv(
        os.path.join(a.out, "top_negatives.csv"), index=False, float_format="%.5f")
    thr, thr_info = {}, {}
    for lv in LEVELS[1:]:
        s = hn[lv.lower()].values
        thr[lv] = float(np.quantile(s, 1 - fmr, method="higher"))
        thr_info[lv] = {"threshold": thr[lv], "n_negatives": int(len(s)),
                        "negatives_at_or_above": int((s >= thr[lv]).sum()),
                        "negative_max": float(s.max()), "negative_median": float(np.median(s))}
    json.dump(thr_info, open(os.path.join(a.out, "thresholds.json"), "w"), indent=1)
    print("thresholds:", {k: round(v, 4) for k, v in thr.items()})

    # ---- 3. recall on synthetic copies ----
    rng = np.random.default_rng(prm["positives_seed"])
    rows, copies = [], []
    for lv in LEVELS:
        for s_idx in rng.choice(n, n_pos, replace=False):
            c, info = make_copy(x[s_idx], lv, rng, prm)
            copies.append(c)
            rows.append({"true_level": lv, "source_index": int(s_idx), "image_id": ids[s_idx],
                         **{k: v for k, v in info.items() if k != "level"}})
    copies = np.stack(copies)
    c64 = to64(copies)
    c_r64 = rank_normalise(c64, prm["L4_matcher"]["blur"], prm["L4_matcher"]["background"])
    src_idx = np.array([r["source_index"] for r in rows])
    t = time.time()
    exact = keys[src_idx] == sha1_keys(copies)
    timer["L0"] += time.time() - t
    t = time.time()
    l1, l2 = pair_scores_l12(x64[src_idx], c64)
    timer["L1"] += time.time() - t
    in_sl = (shortlist(features(copies, backbone), f, sl["k_other"]) == src_idx[:, None]).any(1)
    for q, r in enumerate(rows):
        s3 = S.scores(x64[src_idx[q]], c64[q:q + 1])["l3"][0]
        s3r = S.scores(r64[src_idx[q]], c_r64[q:q + 1])["l3"][0]
        sc = {"l1": float(l1[q]), "l2": float(l2[q]), "l3": float(s3), "l4": float(max(s3, s3r))}
        gated = dict(sc) if in_sl[q] else {**sc, "l3": np.nan, "l4": np.nan}
        r.update({"exact": bool(exact[q]), "in_shortlist": bool(in_sl[q]), **sc,
                  "assigned": level_of(gated, thr, bool(exact[q]))})
    pos = pd.DataFrame(rows)
    pos.to_csv(os.path.join(a.out, "positives.csv"), index=False, float_format="%.5f")
    conf = pd.crosstab(pos.true_level, pos.assigned).reindex(index=LEVELS, columns=LEVELS + ["none"], fill_value=0)
    conf.to_csv(os.path.join(a.out, "confusion.csv"))
    rec = []
    for lv, g in pos.groupby("true_level"):
        r = {"true_level": lv, "n": len(g), "shortlist_recall": g.in_shortlist.mean(),
             "found_any_level": (g.assigned != "none").mean()}
        for up in LEVELS:
            r[f"found_by_{up}"] = g.assigned.isin(LEVELS[:LEVELS.index(up) + 1]).mean()
        rec.append(r)
    rec = pd.DataFrame(rec)
    rec.to_csv(os.path.join(a.out, "recall.csv"), index=False, float_format="%.4f")

    # ---- 4. contamination of every image against other splits ----
    t = time.time()
    cross_exact = pd.Series(keys).groupby(keys).transform(lambda s: len(set(split[s.index])) > 1).values
    timer["L0"] += time.time() - t
    allowed = lambda r: split[r, None] != split[None, :]  # noqa: E731
    t = time.time()
    b1, j1 = best_match(x64, allowed, dihedral=False)
    timer["L1"] += time.time() - t
    t = time.time()
    b2, j2 = best_match(x64, allowed, dihedral=True)
    timer["L2"] += time.time() - t
    cr = pairs[pairs.cross_split]
    both = pd.concat([cr.rename(columns={"i": "q", "j": "m"}), cr.rename(columns={"j": "q", "i": "m"})],
                     ignore_index=True)
    best3 = both.loc[both.groupby("q").l3.idxmax()].set_index("q") if len(both) else pd.DataFrame()
    best4 = both.loc[both.groupby("q").l4.idxmax()].set_index("q") if len(both) else pd.DataFrame()
    v1 = set(open(a.v1_contaminated).read().splitlines()) - {""} if os.path.exists(a.v1_contaminated) else set()
    con = pd.DataFrame({"image_id": ids, "split": split, "source": src, "label": sp.label.values,
                        "exact_cross_split": cross_exact,
                        "l1": b1, "l1_match": ids[j1], "l2": b2, "l2_match": ids[j2]})
    for name, b in (("l3", best3), ("l4", best4)):
        con[name] = [b[name].get(q, np.nan) if len(b) else np.nan for q in range(n)]
        con[f"{name}_match"] = [ids[int(b.m[q])] if len(b) and q in b.index else "" for q in range(n)]
    con["level"] = [level_of({k: con[k].values[q] for k in ("l1", "l2", "l3", "l4")}, thr,
                             bool(con.exact_cross_split.values[q])) for q in range(n)]
    con["v1_contaminated"] = con.image_id.isin(v1)
    con.to_csv(os.path.join(a.out, "contamination.csv"), index=False, float_format="%.5f")
    for c in ("l1", "l2", "l3", "l4", "l3_rank"):
        pairs[c] = pairs[c].round(5)
    pairs.assign(id_i=ids[pairs.i], id_j=ids[pairs.j]).to_csv(
        os.path.join(a.out, "pairs.csv.gz"), index=False)

    # ---- 5. summaries ----
    prof = {}
    for s_ in ("test", "val", "train"):
        g = con[con.split == s_]
        prof[s_] = {"n": int(len(g)), **{f"contaminated_up_to_{lv}": int(g.level.isin(LEVELS[:k + 1]).sum())
                                         for k, lv in enumerate(LEVELS)},
                    "by_level": g.level.value_counts().to_dict(),
                    "by_source_up_to_L4": g[g.level != "none"].source.value_counts().to_dict()}
    te = con[con.split == "test"]
    agree = {"v1_flagged": int(te.v1_contaminated.sum()),
             "v1_flagged_found_up_to_L2": int((te.v1_contaminated & te.level.isin(LEVELS[:3])).sum()),
             "v1_flagged_found_up_to_L4": int((te.v1_contaminated & (te.level != "none")).sum()),
             "new_up_to_L4_not_in_v1": int((~te.v1_contaminated & (te.level != "none")).sum())}
    n_scored = {"L0": n + len(pos), "L1": n * (n - 1) // 2 + len(pos), "L2": n * (n - 1) // 2 + len(pos),
                "L3": len(pairs) + len(pos), "L4": len(pairs) + len(pos)}
    summ = {"n_images": n, "search_variants": S.n_variants, "candidate_pairs": int(len(pairs)),
            "thresholds": thr_info, "recall": rec.to_dict("records"), "confusion": conf.to_dict(),
            "contamination": prof, "agreement_with_v1": agree, "runtime_s": timer,
            "comparisons": n_scored, "backbone": backbone, "n_pos_per_level": n_pos}
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)

    md = ["## Thresholds (hard different-patient Figshare pairs, false-match rate %g)" % fmr, "",
          "| Level | Threshold | Negatives | At or above | Max | Median |", "|---|---|---|---|---|---|"]
    md += [f"| {lv} | {v['threshold']:.4f} | {v['n_negatives']} | {v['negatives_at_or_above']} | "
           f"{v['negative_max']:.4f} | {v['negative_median']:.4f} |" for lv, v in thr_info.items()]
    md += ["", f"## Recall on synthetic copies ({n_pos} per level)", "",
           "| True level | Shortlist recall | Found by L0 | L1 | L2 | L3 | L4 |", "|---|---|---|---|---|---|---|"]
    md += [f"| {r.true_level} | {r.shortlist_recall:.3f} | " + " | ".join(f"{r[f'found_by_{lv}']:.3f}" for lv in LEVELS)
           + " |" for _, r in rec.iterrows()]
    md += ["", "## Confusion (rows true level, columns lowest matching level)", "",
           "| True | " + " | ".join(conf.columns) + " |", "|---|" + "---|" * len(conf.columns),
           *[f"| {lv} | " + " | ".join(str(v) for v in conf.loc[lv].values) + " |" for lv in conf.index], "",
           "## Contamination against other splits", "", "| Split | n | " + " | ".join(f"up to {lv}" for lv in LEVELS)
           + " |", "|---|---|" + "---|" * len(LEVELS)]
    md += [f"| {s_} | {p['n']} | " + " | ".join(str(p[f'contaminated_up_to_{lv}']) for lv in LEVELS) + " |"
           for s_, p in prof.items()]
    md += ["", "Agreement with v1 (test): " + json.dumps(agree), "",
           "Runtime (s): " + json.dumps({k: round(v, 1) for k, v in timer.items()}), ""]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(md))
    print("\n".join(md))

    hit = con[(con.split != "train") & con.level.isin(["L3", "L4"]) & ~con.v1_contaminated].copy()
    if len(hit):
        idx = {v: k for k, v in enumerate(ids)}
        hit["i"] = hit.image_id.map(idx)
        hit["j"] = [idx[m4 if lv == "L4" and m4 else m3] for lv, m3, m4 in zip(hit.level, hit.l3_match, hit.l4_match)]
        hit["score"] = np.where(hit.level == "L4", hit.l4, hit.l3)
        montage(hit.sort_values("score", ascending=False), x, sp, os.path.join(a.out, "matches_L3_L4.png"))
    return summ


if __name__ == "__main__":
    main()
