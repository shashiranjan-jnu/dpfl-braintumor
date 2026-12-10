import json
import os

from scripts.gpu_hours import gpu_hours


def test_shared_runs_counted_once(tmp_path):
    res = tmp_path
    for rid, t in (("a", 3600.0), ("b", 1800.0)):
        os.makedirs(res / "runs" / rid)
        json.dump({"train_seconds": t}, open(res / "runs" / rid / "metrics.json", "w"))
    man = {"grids": {"g1": {"group": "x", "run_ids": ["a", "b"]}, "g2": {"group": "y", "run_ids": ["a"]}}}
    json.dump(man, open(res / "FROZEN_MANIFEST_vt.json", "w"))
    df, total = gpu_hours(str(res), "vt")
    assert total["n_listed"] == 3 and total["n_unique_timed"] == 2
    assert abs(total["hours_total"] - 1.5) < 1e-9
    assert abs(df.set_index("grid").loc["g2", "hours"] - 1.0) < 1e-9
