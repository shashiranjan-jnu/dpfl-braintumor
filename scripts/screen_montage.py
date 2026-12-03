"""Step 7.3: pictures of the screened matches for a visual check (D79). CPU, needs the curated images.

    python scripts/screen_montage.py --data-dir DATA --screen results/screen/recal --out results/screen/recal

For every test and validation image matched to another split (recalibrated thresholds) that v1 did not flag, the
image and its best match at the lowest matching level, sorted by level and then by score, 12 pairs per page
(montage_new_*.png). Also the 12 highest hard negatives that share a Figshare id stem (montage_stem_pairs.png).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.screen_recalibrate import stems  # noqa: E402
from scripts.screen_v2 import load, montage  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--screen", default=os.path.join(ROOT, "results", "screen", "recal"))
    ap.add_argument("--pairs", default=os.path.join(ROOT, "results", "screen", "pairs.csv.gz"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "screen", "recal"))
    a = ap.parse_args(argv)
    x, sp = load(a.data_dir)
    ids = sp.image_id.to_numpy(dtype=str)
    idx = {v: k for k, v in enumerate(ids)}
    con = pd.read_csv(os.path.join(a.screen, "contamination.csv"))
    new = con[(con.split != "train") & (con.level != "none") & ~con.v1_contaminated].copy()
    col = {"L1": "l1", "L2": "l2", "L3": "l3", "L4": "l4"}
    new = new[new.level.isin(list(col))]
    new["i"] = new.image_id.map(idx)
    new["j"] = [idx.get(m) for m in (r[f"{col[r.level]}_match"] for _, r in new.iterrows())]
    new["score"] = [r[col[r.level]] for _, r in new.iterrows()]
    new = new.dropna(subset=["j"]).astype({"j": int}).sort_values(["level", "score"], ascending=[True, False])
    os.makedirs(a.out, exist_ok=True)
    pages = []
    for p, s in enumerate(range(0, len(new), 12)):
        path = os.path.join(a.out, f"montage_new_{p + 1}.png")
        montage(new.iloc[s:s + 12], x, sp, path)
        pages.append(path)
    new[["image_id", "split", "source", "label", "level", "score", "i", "j"]].assign(match=ids[new.j]).to_csv(
        os.path.join(a.out, "new_matches.csv"), index=False)
    pr = pd.read_csv(a.pairs)
    st = stems(sp.patient_id)
    hn = pr[pr.hard_negative & pr.kind.str.contains("neg") & ~pr.exact]
    same = hn[st[hn.i.values] == st[hn.j.values]].sort_values("l4", ascending=False).head(12)
    montage(same.assign(level="stem", score=same.l4), x, sp, os.path.join(a.out, "montage_stem_pairs.png"))
    print(f"{len(new)} new matches on {len(pages)} pages; stem pairs page written")
    return pages


if __name__ == "__main__":
    main()
