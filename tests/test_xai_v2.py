"""Step 7.7 explanation records, data-fraction controls and the matched comparison (D87)."""
import os

import numpy as np
import pandas as pd
import yaml

from src.data.data import load_curated, write_synthetic
from src.run import main as run_one, resolve, run_id

SMALL = {"fl": {"rounds": 3, "local_epochs": 1.0, "mode": "central"}, "dp": {"sample_rate": 0.25},
         "model": {"name": "small_cnn", "pretrained": False}, "optim": {"lr": 0.1}}


def test_records_fraction_and_matched_analysis(tmp_path):
    from scripts.run_grid import expand
    from scripts.xai_v2 import main as analyse
    ddir = write_synthetic(str(tmp_path / "d"), n=160, unit_size=2)
    data = load_curated(ddir)
    res = tmp_path / "results"
    runs = str(res / "runs")
    gd = tmp_path / "grids"
    gd.mkdir()
    X = {"xai": {"last": 3}}
    grids = {
        "week20_xai_dp": {"fixed": SMALL, "presets": [
            {"dp": {"enabled": True, "target_epsilon": 8.0}, "train": X},
            {"dp": {"enabled": True, "target_epsilon": 16.0, "unit": "unit"}, "train": X}],
            "axes": {"train.seed": [1, 2, 3]}},
        "week20_xai_es": {"fixed": SMALL, "presets": [{"train": {"xai": {"last": 3, "per_round": True}}}],
                          "axes": {"train.seed": [1, 2, 3]}},
        "week20_xai_frac": {"fixed": {**SMALL, "data": {"units": "person"}, "train": X},
                            "presets": [{"data": {"train_fraction": {"frac": f}}} for f in (0.3, 0.8)],
                            "axes": {"train.seed": [1, 2, 3]},
                            "rules": {"train.seed": {s: {"data": {"train_fraction": {"seed": s}}} for s in (1, 2, 3)}}}}
    for name, g in grids.items():
        yaml.safe_dump(g, open(gd / f"{name}.yaml", "w"))
        for c in expand(g):
            run_one(c, ddir, runs, data=data, device="cpu")
    # records
    c = resolve(next(iter(expand(grids["week20_xai_es"]))))
    z = np.load(os.path.join(runs, run_id(c), "xai_v2.npz"))
    n = len(z["rows"])
    assert n > 0 and z["iou_rounds"].shape == (3, n) and z["cam8_rounds"].shape == (3, n, 8, 8)
    assert z["test_probs_rounds"].shape == (3, len(data.idx("test")), 4)
    assert np.allclose(z["test_probs_rounds"].astype(float).sum(-1), 1, atol=1e-2)
    for k in ("iou_best", "iou_avg1"):
        assert z[k].shape == (n,)
    c = resolve(next(iter(expand(grids["week20_xai_dp"]))))
    z = np.load(os.path.join(runs, run_id(c), "xai_v2.npz"))
    assert "iou_rounds" not in z and "iou_avg10" not in z and "iou_avg1" in z    # only 3 releases kept
    # fraction: fewer training images, whole units
    fc = [resolve(c) for c in expand(grids["week20_xai_frac"])]
    import json
    sizes = {c["data"]["train_fraction"]["frac"]: json.load(open(os.path.join(runs, run_id(c), "env.json")))["client_sizes"][0]
             for c in fc}
    assert sizes[0.3] < sizes[0.8] < len(data.idx("train"))
    # analysis inputs: everything in the primary set, a stem table for the two arms
    sp = data.splits
    (res / "screen" / "recal_img").mkdir(parents=True)
    pd.DataFrame({"image_id": sp.image_id, "split": sp.split, "level": "none", "stem_crosses_splits": False}).to_csv(
        res / "screen" / "recal_img" / "contamination.csv", index=False)
    (res / "tables").mkdir()
    pd.DataFrame({"arm": ["v1 record level, eps 8", "v1 patient sampling, eps 16"],
                  "max_eps_single_unit_stems": [300.0, 14.8], "max_eps_multi_unit_stems": [900.0, 103.5]}).to_csv(
        res / "tables" / "week17_stem_eps.csv", index=False)
    sp.to_csv(tmp_path / "splits.csv", index=False)
    s, cp, pa = analyse(["--results", str(res), "--splits", str(tmp_path / "splits.csv"), "--grids-dir", str(gd),
                         "--out", str(tmp_path / "out")])
    assert set(s.arm) == {"record eps 8", "patient eps 16"}
    assert set(cp.control) == {"early stopping", "data fraction"} and len(cp) == 8
    assert cp[["diff", "lo90", "hi90", "p_holm"]].notna().all().all()
    assert ((cp.lo90 <= cp["diff"]) & (cp["diff"] <= cp.hi90)).all()
    assert set(pa.budget) == {16, 32} and pa.pareto_optimal.any()
    assert (tmp_path / "out.md").exists()
