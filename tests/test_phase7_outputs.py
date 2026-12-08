"""Phase 7 manuscript outputs (D91): selection epsilon and figures."""
import os

import pandas as pd
import pytest

from scripts import phase7_figures as p7
from scripts import selection_epsilon as se
from src.privacy import dp as dpm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLES = os.path.join(ROOT, "results", "tables")


def test_config_key_ignores_lr_and_seed():
    a = {"optim": {"lr": 0.02, "momentum": 0.9}, "train": {"seed": 0}, "dp": {"target_epsilon": 8.0}}
    b = {"optim": {"lr": 0.001, "momentum": 0.9}, "train": {"seed": 3}, "dp": {"target_epsilon": 8.0}}
    c = {"optim": {"lr": 0.02, "momentum": 0.9}, "train": {"seed": 0}, "dp": {"target_epsilon": 3.0}}
    assert se.config_key(a) == se.config_key(b) != se.config_key(c)


def test_arm_names():
    assert se.arm_name({"unit": "unit", "target_epsilon": 32.0}) == "patient sampling, eps 32"
    assert se.arm_name({"slice_cap": 2, "noise_multiplier": 11.7333}) == "slice cap m 2, sigma 11.7333"
    assert se.arm_name({"target_epsilon": 8.0}) == "record level, eps 8"


def test_composition_grows_with_runs():
    e1, e4, e5 = (dpm.epsilon_opacus(1.0, 0.1, 1000 * n, 1e-5, "rdp") for n in (1, 4, 5))
    assert e1 < e4 < e5 < 5 * e1


@pytest.mark.skipif(not os.path.exists(os.path.join(TABLES, "week18_tuned.csv")), reason="frozen tables absent")
def test_figures_from_frozen_tables(tmp_path):
    p7.main(["--out-root", str(tmp_path)])
    for name, n in (("p7_privacy_utility", 20), ("p7_slice_cap", 8), ("p7_canary", 4), ("p7_explanations", 32)):
        assert (tmp_path / "figures" / f"{name}.pdf").exists()
        d = pd.read_csv(tmp_path / "figures" / "figure_data" / f"{name}.csv")
        assert len(d) == n, name
    pu = pd.read_csv(tmp_path / "figures" / "figure_data" / "p7_privacy_utility.csv")
    r = pu[(pu.arm == "patient sampling, eps 32") & (pu.which == "selected")].iloc[0]
    assert round(r.bal_acc_primary, 3) == 0.792 and round(r.median_patient_epsilon, 2) == 29.57
    cn = pd.read_csv(tmp_path / "figures" / "figure_data" / "p7_canary.csv")
    assert round(cn.design_max[0], 2) == 3.49


def test_holm_and_metrics():
    from scripts import primary_rescore as pr
    adj = pr.holm([0.01, 0.04, 0.03])
    assert list(adj.round(6)) == [0.03, 0.06, 0.06]
    pred = pd.DataFrame({"image_id": list("abcd"), "y": [0, 1, 2, 3],
                         "p_glioma": [1, 0, 0, 0], "p_meningioma": [0, 0, 0, 1], "p_notumor": [0, 0, 1, 0],
                         "p_pituitary": [0, 1, 0, 0]})
    m = pr.metrics(pred, {"a", "b", "c"})
    assert m["n_test"] == 3 and abs(m["bal_acc"] - 2 / 3) < 1e-12 and m["tumour_missed"] == 0.0
