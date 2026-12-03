"""Step 7.3: graph units, the Gate C count and the per-patient epsilon of graph units (D79). CPU only.

    python scripts/units_v2.py --screen results/screen/recal --pairs results/screen/pairs.csv.gz \
        --out results/units

Units are connected components of a graph on all 3845 images with three kinds of edges.
  v1     the split units of Step 1.4 (a Figshare patient, merged with patients sharing a slice by D18, or a SARTAJ or
         Br35H look-alike group)
  screen every scored pair at or above the recalibrated threshold of some level, or exactly equal (Step 7.2, D78):
         the shortlist pairs of pairs.csv.gz and each image's best cross-split L1 and L2 match
  stem   (sensitivity only) Figshare ids that differ only by a trailing letter (D78)
Screen edges never join two different Figshare units: recorded patient ids are authoritative (D16, D79), and a first
run that allowed it chained 29 Figshare units of glioma and meningioma patients into one component of 798 images
(20.8% of the data), the failure D15 describes. Edges between images of different labels are also left out.
Primary units use v1 and screen edges (recorded ids, D79); stem units add stem edges. Components are found with
union-find; the size of the largest component is reported because chaining merged half of the data once (D15).

Gate C (D79): the v1 splits are kept (option a). The script reports how many test and validation images belong to a
component that crosses splits, which is the number Gate C would compare with 5%, and writes the per-image flags.

Per-patient epsilon: for every graph unit, the number of its training slices k (central) and their counts per
natural3 client, under the record-level sigmas of the frozen runs (scripts/patient_accounting.py, PLD with RDP
fallback). The v1 units are recomputed the same way as a check against week13_patient_eps.
Writes units.csv (one row per image), components.csv, summary.json, summary.md and patient_eps_units.csv.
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
from scripts.patient_accounting import DELTA, Q, STEPS, sigmas  # noqa: E402
from scripts.screen_recalibrate import stems  # noqa: E402
from src.privacy import patient_accounting as pa  # noqa: E402
from src.screen.screen import LEVELS  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class DSU:
    def __init__(self, n: int):
        self.p = np.arange(n)

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        self.p[max(ra, rb)] = min(ra, rb)
        return True

    def labels(self) -> np.ndarray:
        return np.array([self.find(i) for i in range(len(self.p))])


def screen_edges(pairs: pd.DataFrame, con: pd.DataFrame, thr: dict, ids: np.ndarray) -> pd.DataFrame:
    """Matched pairs (i, j, level) from the shortlist pairs and the stored best cross-split L1 and L2 matches."""
    idx = {v: k for k, v in enumerate(ids)}
    rows = []
    hit = pairs.exact.values.astype(bool)
    lv = np.where(hit, "L0", "none").astype(object)
    for L in reversed(LEVELS[1:]):
        ok = ~hit & (pairs[L.lower()].values >= thr[L])
        lv[ok] = L
    m = lv != "none"
    rows.append(pd.DataFrame({"i": pairs.i.values[m], "j": pairs.j.values[m], "level": lv[m], "from": "pairs"}))
    for L, col in (("L1", "l1"), ("L2", "l2")):
        ok = con[col].values >= thr[L]
        rows.append(pd.DataFrame({"i": np.flatnonzero(ok), "j": con[f"{col}_match"][ok].map(idx).values,
                                  "level": L, "from": f"best_{col}"}))
    e = pd.concat(rows, ignore_index=True)
    e[["i", "j"]] = np.sort(e[["i", "j"]].values, axis=1)
    order = {L: k for k, L in enumerate(LEVELS)}
    return (e.assign(o=e.level.map(order)).sort_values("o").drop_duplicates(["i", "j"])
             .drop(columns="o").reset_index(drop=True))


def components(n: int, groups: list[np.ndarray], edges: np.ndarray) -> np.ndarray:
    d = DSU(n)
    for g in groups:
        for k in g[1:]:
            d.union(g[0], k)
    for i, j in edges:
        d.union(int(i), int(j))
    lab = d.labels()
    _, out = np.unique(lab, return_inverse=True)
    return out


def describe(unit: np.ndarray, split: np.ndarray, name: str) -> dict:
    df = pd.DataFrame({"u": unit, "s": split})
    size = df.groupby("u").size()
    crossing = df.groupby("u").s.nunique() > 1
    cross_img = df.u.map(crossing).values
    tr_units = df[df.s == "train"].u.nunique()
    return {"name": name, "components": int(len(size)), "train_units": int(tr_units),
            "largest": int(size.max()), "largest_share": float(size.max() / len(df)),
            "size_quantiles": {str(q): float(size.quantile(q)) for q in (0.5, 0.9, 0.99)},
            "crossing_components": int(crossing.sum()),
            **{f"{s}_in_crossing": int((cross_img & (split == s)).sum()) for s in ("train", "val", "test")},
            "test_share_in_crossing": float((cross_img & (split == "test")).sum() / (split == "test").sum())}


def unit_eps(tr: pd.DataFrame, col: str, sig: dict, cache: dict) -> pd.DataFrame:
    rows = []
    for u, g in tr.groupby(col):
        for part in ("central", "natural3"):
            ks = [len(g)] if part == "central" else sorted(g.groupby("natural3").size().tolist(), reverse=True)
            for e, s in sig.items():
                key = (tuple(ks), s)
                if key not in cache:
                    cache[key] = pa.epsilon(s, ks, None, Q, STEPS, DELTA)
                rows.append({"units": col, "unit": u, "partition": part, "k": len(g), "client_ks": " ".join(map(str, ks)),
                             "figshare": bool((g.source == "figshare").any()), "record_eps": e, "sigma": s,
                             "eps": cache[key][0], "eps_method": cache[key][1]})
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--splits", default=os.path.join(ROOT, "data_manifest", "splits_v1.csv"))
    ap.add_argument("--screen", default=os.path.join(ROOT, "results", "screen", "recal"))
    ap.add_argument("--pairs", default=os.path.join(ROOT, "results", "screen", "pairs.csv.gz"))
    ap.add_argument("--protocol", default=os.path.join(ROOT, "configs", "protocol_v2.yaml"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "units"))
    ap.add_argument("--no-accounting", action="store_true", help="skip the per-patient epsilon (tests)")
    a = ap.parse_args(argv)
    sp = pd.read_csv(a.splits, dtype={"patient_id": str})
    n, ids, split = len(sp), sp.image_id.to_numpy(dtype=str), sp.split.to_numpy(dtype=str)
    con = pd.read_csv(os.path.join(a.screen, "contamination.csv"))
    if not (con.image_id.to_numpy(dtype=str) == ids).all():
        raise ValueError("contamination.csv is not aligned with the splits file")
    thr = json.load(open(os.path.join(a.screen, "summary.json")))["thresholds_recal"]
    os.makedirs(a.out, exist_ok=True)

    e = screen_edges(pd.read_csv(a.pairs), con, thr, ids)
    fig_u = (sp.source == "figshare").values
    e["figshare_cross_patient"] = fig_u[e.i] & fig_u[e.j] & (sp.unit.values[e.i] != sp.unit.values[e.j])
    e["label_differs"] = sp.label.values[e.i] != sp.label.values[e.j]
    e["used"] = ~e.figshare_cross_patient & ~e.label_differs
    e["cross_split"] = split[e.i] != split[e.j]
    e["same_v1_unit"] = sp.unit.values[e.i] == sp.unit.values[e.j]
    e.assign(id_i=ids[e.i], id_j=ids[e.j]).to_csv(os.path.join(a.out, "edges.csv"), index=False)
    v1_groups = [np.flatnonzero(sp.unit.values == u) for u in np.unique(sp.unit.values)]
    st = stems(sp.patient_id)
    fig = (sp.source == "figshare").values
    stem_groups = [np.flatnonzero(fig & (st == s)) for s in np.unique(st[fig])]
    u_v1 = components(n, v1_groups, np.empty((0, 2), int))
    used = e.loc[e.used, ["i", "j"]].values
    u_graph = components(n, v1_groups, used)
    u_stem = components(n, v1_groups + stem_groups, used)
    units = pd.DataFrame({"image_id": ids, "split": split, "source": sp.source.values, "label": sp.label.values,
                          "unit_v1": sp.unit.values, "unit_graph": u_graph, "unit_stem": u_stem})
    for col, u in (("graph", u_graph), ("stem", u_stem)):
        crossing = pd.Series(split).groupby(u).nunique()
        units[f"{col}_crosses_splits"] = crossing.reindex(u).values > 1
    units.to_csv(os.path.join(a.out, "units.csv"), index=False)
    desc = [describe(u, split, nm) for nm, u in (("v1", u_v1), ("graph", u_graph), ("graph+stem", u_stem))]
    comp = []
    for nm, u in (("graph", u_graph), ("graph+stem", u_stem)):
        df = units.assign(u=u)
        g = df.groupby("u")
        comp.append(pd.DataFrame({"units": nm, "size": g.size(), "n_v1_units": g.unit_v1.nunique(),
                                  "splits": g.split.agg(lambda s: "/".join(sorted(set(s)))),
                                  "sources": g.source.agg(lambda s: "/".join(sorted(set(s)))),
                                  "labels": g.label.agg(lambda s: "/".join(sorted(set(s))))}))
    comp = pd.concat(comp).reset_index().rename(columns={"u": "component"})
    comp.to_csv(os.path.join(a.out, "components.csv"), index=False)
    largest_ok = all(d["largest_share"] <= 0.05 for d in desc)

    summ = {"edges": {"total": int(len(e)), "used": int(e.used.sum()),
                      "figshare_cross_patient_left_out": int(e.figshare_cross_patient.sum()),
                      "label_differs_left_out": int(e.label_differs.sum()), "cross_split": int(e.cross_split.sum()),
                      "new_links_between_v1_units": int((~e.same_v1_unit & e.used).sum()),
                      "by_level": e.level.value_counts().to_dict()},
            "units": desc, "largest_component_within_5pct": largest_ok,
            "label_mixed_components": {nm: int((c.labels.str.contains("/")).sum())
                                       for nm, c in comp.groupby("units")},
            "gate_c": "v1 splits kept (option a, D79); counts reported, test images of crossing components are "
                      "removed from the screened evaluation"}

    if not a.no_accounting:
        sig = sigmas(a.results)
        tr = units[units.split == "train"].merge(sp[["image_id", "natural3"]], on="image_id")
        cache: dict = {}
        eps = pd.concat([unit_eps(tr, c, sig, cache) for c in ("unit_v1", "unit_graph", "unit_stem")])
        eps.to_csv(os.path.join(a.out, "patient_eps_units.csv"), index=False)
        rows = []
        for (uc, part, e_), g in eps.groupby(["units", "partition", "record_eps"]):
            for nm, h in (("all", g), ("figshare", g[g.figshare])):
                rows.append({"units": uc, "partition": part, "record_eps": e_, "subset": nm, "n": len(h),
                             "median_k": h.k.median(), "max_k": int(h.k.max()), "median_eps": h.eps.median(),
                             "p90_eps": h.eps.quantile(0.9), "max_eps": h.eps.max(),
                             "n_rdp_fallback": int((h.eps_method == "rdp").sum())})
        es = pd.DataFrame(rows)
        es.to_csv(os.path.join(a.out, "patient_eps_summary.csv"), index=False)
        summ["patient_eps"] = es.to_dict("records")
        w13 = os.path.join(a.results, "tables", "week13_patient_eps.csv")
        if os.path.exists(w13):                                          # v1 units must reproduce Step 7.1
            old = pd.read_csv(w13)
            chk = old[(old.partition.isin(["central", "natural3"])) & (old.units == "all units")]
            new = es[(es.units == "unit_v1") & (es.subset == "all")]
            mm = chk.merge(new, on=["partition", "record_eps"], suffixes=("_w13", ""))
            summ["check_v1_against_week13_max_abs_diff"] = float((mm.median_eps_w13 - mm.median_eps).abs().max()
                                                                 if len(mm) else np.nan)

    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=float)
    md = ["| Units | Components | Training units | Largest (share) | Crossing | Test in crossing | Val in crossing |",
          "|---|---|---|---|---|---|---|"]
    md += [f"| {d['name']} | {d['components']} | {d['train_units']} | {d['largest']} ({d['largest_share']:.3f}) | "
           f"{d['crossing_components']} | {d['test_in_crossing']} ({d['test_share_in_crossing']:.3f}) | "
           f"{d['val_in_crossing']} |" for d in desc]
    md += ["", f"Edges: {summ['edges']}", f"Largest component within 5% of the images: {largest_ok}",
           f"Components with more than one label: {summ['label_mixed_components']}"]
    if "patient_eps" in summ:
        md += ["", "| Units | Partition | Record eps | Subset | n | Median k | Max k | Median eps | 90th pct | Max eps |",
               "|---|---|---|---|---|---|---|---|---|---|"]
        md += [f"| {r['units']} | {r['partition']} | {r['record_eps']:g} | {r['subset']} | {r['n']} | {r['median_k']:g} | "
               f"{r['max_k']} | {r['median_eps']:.2f} | {r['p90_eps']:.2f} | {r['max_eps']:.2f} |"
               for r in summ["patient_eps"]]
        md += ["", f"Check, v1 units against week13_patient_eps (largest difference of median eps): "
                   f"{summ.get('check_v1_against_week13_max_abs_diff')}"]
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    return summ


if __name__ == "__main__":
    main()
