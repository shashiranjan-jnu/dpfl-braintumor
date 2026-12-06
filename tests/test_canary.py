"""Step 7.6 person units and synthetic canary patients (D81, D85)."""
import json
import os

import numpy as np
import pandas as pd
import pytest
import torch

from src.data.data import add_canaries, canary_images, load_curated, person_units, with_units, write_synthetic
from src.run import main as run_one

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPEC = {"n": 10, "k": 3, "seed": 7, "p": 0.5}


def _cfg(**over):
    c = {"fl": {"rounds": 2, "local_epochs": 1.0, "mode": "central"}, "dp": {"sample_rate": 0.25},
         "model": {"name": "small_cnn", "pretrained": False}, "optim": {"lr": 0.1}}
    for k, v in over.items():
        c.setdefault(k, {}).update(v)
    return c


def test_canary_images_are_fixed_by_seed():
    a, la = canary_images(5, 4, 3)
    b, lb = canary_images(5, 4, 3)
    c, _ = canary_images(5, 4, 4)
    assert a.shape == (20, 128, 128) and a.dtype == np.uint8 and np.array_equal(a, b) and np.array_equal(la, lb)
    assert not np.array_equal(a, c)
    within = np.corrcoef(a[0].ravel(), a[1].ravel())[0, 1]          # slices of one patient resemble each other
    across = np.corrcoef(a[0].ravel(), a[4].ravel())[0, 1]
    assert within > across


def test_add_canaries_includes_only_drawn_patients(tmp_path):
    data = load_curated(write_synthetic(str(tmp_path / "d"), n=80, unit_size=2))
    clients = [data.idx("train")[:20], data.idx("train")[20:]]
    d1, c1, t1 = add_canaries(data, clients, SPEC, include_seed=1)
    d2, c2, t2 = add_canaries(data, clients, SPEC, include_seed=2)
    n0 = len(data.splits)
    assert len(d1.splits) == n0 + 30 and d1.x.shape[0] == n0 + 30 and (d1.splits.split.values[n0:] == "canary").all()
    assert torch.equal(d1.x[n0:], d2.x[n0:])                           # same canaries, other inclusion draw
    assert not (t1.included.values == t2.included.values).all()
    for j, (old, new) in enumerate(zip(clients, c1)):
        extra = np.setdiff1d(new, old)
        want = t1.row.values[t1.included.values & (t1.client.values == j)]
        assert np.array_equal(np.sort(extra), np.sort(want))
    assert len(np.intersect1d(d1.splits.unit.values[n0:], data.splits.unit.values)) == 0
    assert d1.splits.unit.values[n0:].reshape(10, 3).std(1).max() == 0       # one unit per canary patient
    assert len(d1.idx("test")) == len(data.idx("test"))


def test_person_units_merge_stems_and_keep_v1_units():
    sp = pd.read_csv(os.path.join(ROOT, "data_manifest", "splits_v1.csv"), dtype={"patient_id": str})
    u = person_units(sp)
    tr_fig = (sp.split == "train").values & (sp.source == "figshare").values
    assert len(np.unique(u[tr_fig])) == 115                           # D81
    assert pd.Series(u).groupby(sp.unit.values).nunique().max() == 1  # a v1 unit is never split
    assert (pd.Series(sp.split.values).groupby(u).nunique() > 1).sum() > 0   # stems that cross splits exist


def test_run_with_canaries_and_person_units(tmp_path):
    ddir = write_synthetic(str(tmp_path / "d"), n=120, unit_size=3)
    data = load_curated(ddir)
    out = str(tmp_path / "runs")
    base = run_one(_cfg(), ddir, out, data=data, device="cpu")
    can = {"canaries": SPEC}
    rids = [run_one(_cfg(data=can, train={"seed": s}), ddir, out, data=data, device="cpu") for s in (1, 2)]
    for rid in rids:
        t = pd.read_csv(os.path.join(out, rid, "canaries.csv"))
        assert len(t) == 30 and t.loss.notna().all() and {"z0", "z3", "included"} <= set(t.columns)
        m = json.load(open(os.path.join(out, rid, "metrics.json")))
        assert m["privacy"]["canaries"]["n"] == 10
        pr = pd.read_csv(os.path.join(out, rid, "predictions.csv"))
        assert len(pr) == len(data.idx("test")) and not pr.image_id.str.startswith("canary").any()
    assert len({base, *rids}) == 3
    assert len(data.splits) == 120                                    # the shared data object is not changed
    # person units with unit-level DP and a unit-level central shadow model
    pu = {"units": "person"}
    run_one(_cfg(data=pu, dp={"enabled": True, "noise_multiplier": 1.0, "unit": "unit"}), ddir, out, data=data,
            device="cpu")
    run_one(_cfg(data={**pu, "shadow": {"seed": 0, "frac": 0.5}},
                 dp={"enabled": True, "noise_multiplier": 1.0, "unit": "unit"}), ddir, out, data=data, device="cpu")
    with pytest.raises(ValueError):
        run_one(_cfg(data={"units": "stem"}), ddir, out, data=data, device="cpu")
    w = with_units(data, np.arange(len(data.splits)))
    assert (w.splits.unit_v1.values == data.splits.unit.values).all() and w.x is data.x


def test_lira_v2_reproduces_the_screened_v1_audit(tmp_path):
    """v1 no-DP natural3 targets with their shadows give the week17img stem-screened values (D82, D85)."""
    import yaml
    from scripts import make_shadow_grid as msg
    from scripts.lira_v2 import main
    if not os.path.exists(os.path.join(ROOT, "results", "audit")) or not os.path.exists(
            os.path.join(ROOT, "results", "screen", "recal_img", "contamination.csv")):
        pytest.skip("no stored audit")
    yaml.safe_dump({"name": "t", "presets": [msg.LIRA_TARGETS[0]], "axes": {"train.seed": [1, 2, 3, 4, 5]}},
                   open(tmp_path / "t.yaml", "w"))
    g = yaml.safe_load(open(os.path.join(ROOT, "configs", "grids", "week07_lira_shadows.yaml")))
    g["presets"] = g["presets"][:1]
    yaml.safe_dump(g, open(tmp_path / "s.yaml", "w"))
    s = main(["--grids-dir", str(tmp_path), "--targets", "t", "--shadows", "s", "--out", str(tmp_path / "o")]).set_index("metric")
    old = pd.read_csv(os.path.join(ROOT, "results", "tables", "week17img_mia_screened_stem.csv"))
    old = old[(old.regime == "no DP") & (old.variant == "pooled")].set_index("metric")
    assert abs(s.loc["image_tpr_at_fpr_0.01", "mean"] - old.loc["tpr_at_fpr_0.01", "mean"]) < 1e-9
    assert abs(s.loc["image_auc", "mean"] - old.loc["auc", "mean"]) < 1e-9
    units = pd.read_csv(os.path.join(ROOT, "results", "tables", "week17img_mia_units.csv"))
    u = units[(units.regime == "no DP") & (units.units == "stem_fig") & (units.attack == "online") & (units.metric == "auc")]
    assert abs(s.loc["patient_online_auc", "mean"] - u["mean"].iloc[0]) < 1e-9
