"""Step 7.2 per-image null for the screening thresholds (D80). CPU, needs the curated images, about 1 to 1.5 hours.

    python scripts/screen_null.py --data-dir DATA --screen results/screen --out results/screen/null.csv

A test image counts as contaminated when its best match in another split clears the threshold, so the false-match
rate that matters is per image: the share of images with no copy anywhere whose best match still clears it. The
notebook 23 thresholds were set per pair on 5 hard negatives per image, while L1 and L2 were then applied to all
pairs, so the per-image rate was far above 0.1% (the pictures of notebook 24 show many near-threshold Figshare pairs
that are different slices). This script reproduces the search exactly as it is applied, on images known to have no
copy among the candidates: for every Figshare image, the candidates are the Figshare images of other id stems.
  L1, L2   best score over all such images (as best_match on all pairs)
  L3, L4   best score over its k_other most similar such images by the shortlist features (as in screening)
Writes one row per Figshare image with the four maxima and the arg-max image. Same-stem images are left out as
candidates because they may be the same patient (D78).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.screen_recalibrate import stems  # noqa: E402
from scripts.screen_v2 import load, score_pairs  # noqa: E402
from src.screen.screen import Search, best_match, features, rank_normalise, shortlist, to64  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--screen", default=os.path.join(ROOT, "results", "screen"))
    ap.add_argument("--protocol", default=os.path.join(ROOT, "configs", "protocol_v2.yaml"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "screen", "null.csv"))
    ap.add_argument("--backbone", default=None)
    ap.add_argument("--limit", type=int, default=None, help="first n Figshare images only (tests)")
    a = ap.parse_args(argv)
    prm = yaml.safe_load(open(a.protocol))["screening"]
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    x, sp = load(a.data_dir)
    ids = sp.image_id.to_numpy(dtype=str)
    st = stems(sp.patient_id)
    fig = np.flatnonzero((sp.source == "figshare").values & (st != ""))
    q = fig[:a.limit] if a.limit else fig
    x64 = to64(x)
    r64 = rank_normalise(x64, prm["L4_matcher"]["blur"], prm["L4_matcher"]["background"])
    sg = prm["L3_search"]
    S = Search(rotations=tuple(range(-sg["rotation_deg"], sg["rotation_deg"] + 1, sg["rotation_step_deg"])),
               zoom_lo=sg["zoom"][0], zoom_hi=sg["zoom"][1], zoom_step=sg["zoom_step"], max_shift=sg["max_shift_px"])
    t0 = time.time()
    # L1 and L2 over all Figshare images of other stems (indices within fig)
    sf = st[fig]
    allowed = lambda r: sf[r, None] != sf[None, :]  # noqa: E731
    pos = np.searchsorted(fig, q)
    b1, j1 = best_match(x64[fig], allowed, dihedral=False)
    b2, j2 = best_match(x64[fig], allowed, dihedral=True)
    # L3 and L4 over the k_other nearest such images
    f = features(x[fig], a.backbone or prm["shortlist"]["backbone"])
    L = shortlist(f[pos], f, prm["shortlist"]["k_other"], lambda r: sf[pos[r], None] != sf[None, :])
    pairs = np.array([(min(fig[pos[r]], fig[c]), max(fig[pos[r]], fig[c])) for r in range(len(pos)) for c in L[r]
                      if c >= 0])
    pairs = np.unique(pairs, axis=0)
    timer = {"L3": 0.0, "L4": 0.0}
    sc = score_pairs(pairs, x64, r64, S, timer)
    both = pd.concat([sc.rename(columns={"i": "q", "j": "m"}), sc.rename(columns={"j": "q", "i": "m"})],
                     ignore_index=True)
    both = both[both.q.isin(fig[pos])]
    m3 = both.loc[both.groupby("q").l3.idxmax()].set_index("q")
    m4 = both.loc[both.groupby("q").l4.idxmax()].set_index("q")
    out = pd.DataFrame({"image_id": ids[fig[pos]], "split": sp.split.values[fig[pos]], "stem": st[fig[pos]],
                        "l1": b1[pos], "l1_match": ids[fig[j1[pos]]], "l2": b2[pos], "l2_match": ids[fig[j2[pos]]],
                        "l3": m3.l3.reindex(fig[pos]).values, "l3_match": ids[m3.m.reindex(fig[pos]).values.astype(int)],
                        "l4": m4.l4.reindex(fig[pos]).values, "l4_match": ids[m4.m.reindex(fig[pos]).values.astype(int)]})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_csv(a.out, index=False, float_format="%.5f")
    print(f"{len(out)} Figshare images, {len(pairs)} L3/L4 pairs, {(time.time() - t0) / 60:.1f} min "
          f"(L3 {timer['L3']:.0f} s, L4 {timer['L4']:.0f} s)")
    for p in (0.99, 0.999):
        print(f"per-image quantile {p}:", out[["l1", "l2", "l3", "l4"]].quantile(p, interpolation="higher")
              .round(4).to_dict())
    return out


if __name__ == "__main__":
    main()
