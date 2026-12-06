"""Step 7.2 screening L0 to L4 (D76)."""
import json
import os

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from scipy.ndimage import gaussian_filter

from src.screen.screen import (LEVELS, Search, apply_d4, d4, make_copy, pair_scores_l12, rank_normalise,
                               sha1_keys, shortlist, to64, best_match)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRM = yaml.safe_load(open(os.path.join(ROOT, "configs", "protocol_v2.yaml")))["screening"]


def brain(rng, n=128):
    """Smooth textured ellipse on a black background, a crude stand-in for a slice."""
    yy, xx = np.mgrid[:n, :n]
    a, b = rng.uniform(30, 56, 2)
    cx, cy = rng.uniform(52, 76, 2)
    m = ((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2 < 1
    f = gaussian_filter(rng.normal(size=(n, n)), rng.uniform(1.5, 3.5))
    f = (f - f.min()) / (f.max() - f.min())
    return (m * (30 + 220 * f)).astype(np.uint8)


@pytest.fixture(scope="module")
def imgs():
    rng = np.random.default_rng(0)
    return np.stack([brain(rng) for _ in range(12)])


def test_d4_is_the_dihedral_group():
    t = torch.arange(16.0).reshape(4, 4)
    g = d4(t)
    assert g.shape == (8, 4, 4) and torch.equal(g[0], t)
    assert len({tuple(v.flatten().tolist()) for v in g}) == 8
    for k in range(8):                                             # numpy and torch versions agree
        assert np.array_equal(apply_d4(t.numpy(), k), g[k].numpy())


def test_scores_are_nested_and_match_plain_ncc(imgs):
    S = Search()
    x = to64(imgs)
    r = S.scores(x[0], x[1:6])
    assert np.all(r["l1"] <= r["l2"] + 1e-5) and np.all(r["l2"] <= r["l3"] + 1e-5)
    l1, l2 = pair_scores_l12(np.repeat(x[:1], 5, 0), x[1:6])
    assert np.allclose(r["l1"], l1, atol=1e-4) and np.allclose(r["l2"], l2, atol=1e-4)
    assert abs(S.scores(x[0], x[:1])["l3"][0] - 1) < 1e-4       # an image matches itself


def test_each_level_finds_its_own_copies(imgs):
    S = Search()
    rng = np.random.default_rng(1)
    x = to64(imgs)
    for i in range(4):
        c2 = to64(apply_d4(imgs[i], 5)[None])
        r = S.scores(x[i], c2)
        assert r["l2"][0] > 0.999 and r["l1"][0] < 0.95             # D4 found at L2, not at L1
        c3, info = make_copy(imgs[i], "L3", rng, PRM)
        assert S.scores(x[i], to64(c3[None]))["l3"][0] > 0.95, info
    # a different image scores lower than a copy at every level
    c3, _ = make_copy(imgs[0], "L3", rng, PRM)
    assert S.scores(x[1], to64(c3[None]))["l3"][0] < S.scores(x[0], to64(c3[None]))["l3"][0]


def test_rank_normalise_removes_monotone_intensity_changes(imgs):
    a = to64(imgs[:1])
    for g in (0.7, 1.5):
        b = 255 * (a / 255) ** g
        assert np.corrcoef(rank_normalise(a).ravel(), rank_normalise(b).ravel())[0, 1] > 0.995


def test_copies_are_reproducible_and_l0_is_exact(imgs):
    for lv in LEVELS:
        c1, i1 = make_copy(imgs[0], lv, np.random.default_rng(5), PRM)
        c2, i2 = make_copy(imgs[0], lv, np.random.default_rng(5), PRM)
        assert np.array_equal(c1, c2) and i1 == i2 and c1.shape == imgs[0].shape and c1.dtype == np.uint8
    c0, _ = make_copy(imgs[0], "L0", np.random.default_rng(0), PRM)
    assert sha1_keys(c0[None])[0] == sha1_keys(imgs[:1])[0]


def test_shortlist_and_best_match_respect_the_mask():
    rng = np.random.default_rng(0)
    f = rng.normal(size=(30, 8))
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    grp = np.arange(30) % 3
    L = shortlist(f, f, 4, lambda r: grp[r, None] != grp[None, :])
    assert np.all(grp[L] != grp[:, None])
    x = rng.random((30, 64, 64)).astype(np.float32)
    b, j = best_match(x, lambda r: grp[r, None] != grp[None, :])
    assert np.all(grp[j] != grp)


def test_pipeline_end_to_end(tmp_path, imgs):
    """Planted copies across splits are found at their level; outputs are complete."""
    from scripts.screen_v2 import main
    rng = np.random.default_rng(3)
    base = np.stack([brain(rng) for _ in range(40)])
    n = len(base)
    split = np.array(["train"] * 24 + ["val"] * 8 + ["test"] * 8)
    base[24] = base[0]                                             # L0 into val
    base[32] = apply_d4(base[1], 6)                                # L2 into test
    base[33], _ = make_copy(base[2], "L3", np.random.default_rng(9), PRM)   # L3 into test
    sp = pd.DataFrame({"image_id": [f"figshare:{k}.mat" for k in range(n)], "source": "figshare",
                       "relpath": [f"{k}.mat" for k in range(n)], "label": "glioma", "label_id": 0,
                       "patient_id": [str(100 + k // 2) for k in range(n)], "unit": np.arange(n) // 2,
                       "split": split})
    d = tmp_path / "d"
    d.mkdir()
    planted = [24, 32, 33]                                         # copies come from another source, no patient id
    sp.loc[planted, "source"] = "sartaj"
    sp.loc[planted, "patient_id"] = ""
    sp.loc[planted, "image_id"] = [f"sartaj:{k}.jpg" for k in planted]
    sp.to_csv(d / "splits_v1.csv", index=False)
    np.savez_compressed(d / "brain_mri_curated_v1.npz", images=base, masks=np.zeros_like(base),
                        labels=np.zeros(n, np.int8), image_ids=np.asarray(sp.image_id.tolist(), dtype=str))
    v1 = tmp_path / "v1.txt"
    v1.write_text("sartaj:32.jpg\n")
    out = tmp_path / "out"
    summ = main(["--data-dir", str(d), "--out", str(out), "--backbone", "pixels", "--n-pos", "4",
                 "--v1-contaminated", str(v1)])
    con = pd.read_csv(out / "contamination.csv")
    lv = dict(zip(con.image_id, con.level))
    assert lv["sartaj:24.jpg"] == "L0" and lv["figshare:0.mat"] == "L0"
    assert lv["sartaj:32.jpg"] in ("L1", "L2")
    assert lv["sartaj:33.jpg"] in ("L1", "L2", "L3", "L4")
    for f in ("thresholds.json", "recall.csv", "confusion.csv", "positives.csv", "pairs.csv.gz", "summary.md"):
        assert (out / f).exists()
    pos = pd.read_csv(out / "positives.csv")
    assert len(pos) == 4 * len(LEVELS) and (pos[pos.true_level == "L0"].assigned == "L0").all()
    assert summ["agreement_with_v1"]["v1_flagged"] == 1
    t = json.load(open(out / "thresholds.json"))
    assert set(t) == {"L1", "L2", "L3", "L4"}

    # Step 7.3 on the same output: recalibration, graph units, pictures (D79)
    from scripts.screen_recalibrate import main as recal
    from scripts.screen_montage import main as pictures
    from scripts.units_v2 import main as units
    recal(["--screen", str(out), "--splits", str(d / "splits_v1.csv"), "--out", str(out / "recal")])
    assert (out / "recal" / "excluded_test.txt").read_text().count("sartaj:32.jpg") == 1
    from scripts.screen_null import main as null                     # per-image calibration (D80)
    nl = null(["--data-dir", str(d), "--screen", str(out), "--out", str(out / "null.csv"), "--backbone", "pixels"])
    assert len(nl) == 37 and nl[["l1", "l2", "l3", "l4"]].notna().all().all()
    assert (nl.l1 <= nl.l2 + 1e-5).all()
    st_ = sp.set_index("image_id").patient_id.astype(str)
    assert (st_[nl.image_id].values != st_[nl.l2_match].values).all()  # candidates are other patients only
    rn = recal(["--screen", str(out), "--splits", str(d / "splits_v1.csv"), "--out", str(out / "recal_img"),
                "--null", str(out / "null.csv")])
    assert rn["calibration"] == "per image"
    assert abs(rn["thresholds_recal"]["L2"] - float(np.quantile(nl.l2, 0.999, method="higher"))) < 1e-5
    u = units(["--splits", str(d / "splits_v1.csv"), "--screen", str(out / "recal"),
               "--pairs", str(out / "pairs.csv.gz"), "--out", str(tmp_path / "units"), "--no-accounting"])
    un = pd.read_csv(tmp_path / "units" / "units.csv").set_index("image_id")
    assert un.unit_graph["sartaj:24.jpg"] == un.unit_graph["figshare:0.mat"]        # the copy joins its source
    assert un.graph_crosses_splits["sartaj:24.jpg"] and not un.graph_crosses_splits["figshare:20.mat"]
    assert u["units"][0]["name"] == "v1" and u["units"][0]["crossing_components"] == 0
    e = pd.read_csv(tmp_path / "units" / "edges.csv")
    assert not e[e.used].figshare_cross_patient.any()
    pictures(["--data-dir", str(d), "--screen", str(out / "recal"), "--pairs", str(out / "pairs.csv.gz"),
              "--out", str(tmp_path / "pics")])
    assert (tmp_path / "pics" / "new_matches.csv").exists()


def test_rescore_matches_the_v1_clean_set(tmp_path):
    """With the v1 contaminated images marked at L2 and nothing else, clean_L2 reproduces the v1 clean scores."""
    from scripts.screen_rescore import main
    per_run = os.path.join(ROOT, "results", "tables", "week07_ncc_sensitivity_per_run.csv")
    if not os.path.exists(per_run):
        pytest.skip("no stored v1 tables")
    sp = pd.read_csv(os.path.join(ROOT, "data_manifest", "splits_v1.csv"))
    v1 = set(open(os.path.join(ROOT, "results", "ncc", "contaminated_test_ids.txt")).read().splitlines()) - {""}
    con = pd.DataFrame({"image_id": sp.image_id, "split": sp.split,
                        "level": np.where(sp.image_id.isin(v1), "L2", "none")})
    (tmp_path / "s").mkdir()
    con.to_csv(tmp_path / "s" / "contamination.csv", index=False)
    main(["--screen", str(tmp_path / "s"), "--out", str(tmp_path / "t" / "x")])
    df = pd.read_csv(tmp_path / "t" / "x_per_run.csv")
    assert np.allclose(df.clean_L2, df.v1_clean) and np.allclose(df.clean_L1, df["all"])
    assert len(df) >= 80                                          # 17 regimes x 5 seeds in v1


def test_resnet_features_are_d4_invariant(imgs, monkeypatch):
    """The feature path used on Kaggle, with random weights so that nothing is downloaded."""
    from torchvision.models import resnet18
    from src.screen import screen
    torch.manual_seed(0)
    net = resnet18(weights=None)
    net.fc = torch.nn.Identity()
    monkeypatch.setitem(screen._NET, "r18", net.eval())
    x = np.stack([imgs[0], apply_d4(imgs[0], 3), imgs[1]])
    f = screen.features(x, "resnet18", batch=2)
    assert f.shape == (3, 512) and np.allclose(np.linalg.norm(f, axis=1), 1, atol=1e-5)
    assert f[0] @ f[1] > 0.9999 and f[0] @ f[2] < f[0] @ f[1]


def test_recalibration_reproduces_notebook_23_and_removes_stem_pairs(tmp_path):
    """On the stored notebook 23 output: the old thresholds are reproduced, and only stem pairs are removed."""
    from scripts.screen_recalibrate import main
    if not os.path.exists(os.path.join(ROOT, "results", "screen", "pairs.csv.gz")):
        pytest.skip("no notebook 23 output")
    s = main(["--out", str(tmp_path)])
    old = json.load(open(os.path.join(ROOT, "results", "screen", "thresholds.json")))
    assert all(abs(s["thresholds_v23"][lv] - old[lv]["threshold"]) < 1e-5 for lv in old)   # pairs.csv.gz keeps 5 decimals
    assert all(s["thresholds_recal"][lv] <= s["thresholds_v23"][lv] for lv in old)
    assert s["n_hard_negatives"] == 11544 and s["n_same_stem"] == 495
    con = pd.read_csv(tmp_path / "contamination.csv")
    assert (con.level_v23 != "none").sum() <= (con.level != "none").sum()     # lower thresholds only add matches


def test_unit_attack_reproduces_v1_patient_auc(tmp_path):
    """On stored logits: the v1 Figshare unit attack equals online_patient_auc of week07_lira, run by run."""
    from scripts.mia_units import main
    lira = os.path.join(ROOT, "results", "tables", "week07_lira_per_run.csv")
    if not (os.path.exists(lira) and os.path.exists(os.path.join(ROOT, "results", "audit"))):
        pytest.skip("no stored LiRA results")
    sp = pd.read_csv(os.path.join(ROOT, "data_manifest", "splits_v1.csv"))
    pd.DataFrame({"image_id": sp.image_id, "unit_graph": sp.unit, "unit_stem": sp.unit}).to_csv(
        tmp_path / "u.csv", index=False)
    main(["--units", str(tmp_path / "u.csv"), "--out", str(tmp_path / "m")])
    new = pd.read_csv(tmp_path / "m_per_run.csv").set_index("run_id")
    old = pd.read_csv(lira).set_index("run_id")
    common = new.index.intersection(old.index)
    assert len(common) >= 25
    assert np.allclose(new.loc[common, "v1_figshare_online_auc"], old.loc[common, "online_patient_auc"], atol=1e-9)


def test_tuned_summary_reproduces_v1_clean_means(tmp_path):
    """The v1 runs at lr 0.02 give the v1 clean-set means of week07_ncc_sensitivity (D83)."""
    from scripts.tuned_summary import main
    if not os.path.exists(os.path.join(ROOT, "results", "screen", "recal_img", "contamination.csv")):
        pytest.skip("no screening output")
    s = main(["--out", str(tmp_path / "t")])
    v1 = s[s.which == "v1 lr 0.02"].set_index("arm")
    old = pd.read_csv(os.path.join(ROOT, "results", "tables", "week07_ncc_sensitivity_per_run.csv"))
    old = old[(old["cfg.train.seed"] >= 1) & (old["cfg.fl.mode"] == "central") & old["cfg.dp.unit"].isna()
              & (old["cfg.dp.target_epsilon"] == 8.0) & (old["cfg.data.scenario"] == "natural3")]
    assert abs(v1.loc["record level, eps 8", "v1_clean"] - old["clean.bal_acc"].mean()) < 1e-9
