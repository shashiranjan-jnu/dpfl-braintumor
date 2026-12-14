import numpy as np
import torch

from src.fl.federated import _median0, gravpp_aggregate


def _p(v):
    return {"a": torch.tensor(v[:2], dtype=torch.float32), "b": torch.tensor(v[2:], dtype=torch.float32)}


def test_median_odd_even():
    x = torch.tensor([[1.0, 5.0], [3.0, 1.0], [2.0, 9.0]])
    assert torch.allclose(_median0(x), torch.tensor([2.0, 5.0]))
    x4 = torch.tensor([[1.0], [2.0], [4.0], [10.0]])
    assert torch.allclose(_median0(x4), torch.tensor([3.0]))
    big = torch.randn(4, 3000)
    assert torch.allclose(_median0(big, chunk=128), torch.from_numpy(np.median(big.numpy(), 0)), atol=1e-6)


def test_identical_updates_move_by_that_update():
    g = _p([0.0, 0.0, 0.0])
    news = [_p([1.0, 2.0, 3.0])] * 3
    out, rho, pw = gravpp_aggregate(g, news, np.array([10.0, 20.0, 30.0]), np.full(3, 0.5))
    assert np.isclose(pw.sum(), 1.0)
    assert torch.allclose(torch.cat([out["a"], out["b"]]), torch.tensor([1.0, 2.0, 3.0]), atol=1e-4)
    assert np.allclose(rho, 0.8 * 0.5 + 0.2 * 1.0)


def test_opposing_client_loses_weight_over_rounds():
    g = _p([0.0, 0.0, 0.0])
    honest = _p([1.0, 1.0, 0.0])
    bad = _p([-1.0, -1.0, 0.0])
    sizes, rho = np.ones(5), np.full(5, 0.5)
    for _ in range(10):
        _, rho, pw = gravpp_aggregate(g, [honest] * 4 + [bad], sizes, rho)
    assert pw[4] < 1e-3 and np.allclose(pw[:4], pw[0])
    assert rho[4] < 0.1


def test_pull_matches_formula():
    g = _p([0.0, 0.0, 0.0])
    news = [_p([1.0, 0.0, 0.0]), _p([2.0, 0.0, 0.0]), _p([0.0, 3.0, 0.0])]
    sizes = np.array([1.0, 2.0, 3.0])
    out, rho, pw = gravpp_aggregate(g, news, sizes, np.full(3, 0.5), gamma=2.0, beta=0.8, eps=1e-6)
    d = np.array([[1, 0, 0], [2, 0, 0], [0, 3, 0]], float)
    ref = np.median(d, 0)
    c = np.maximum(0, d @ ref / (np.linalg.norm(d, axis=1) * np.linalg.norm(ref)))
    rr = 0.8 * 0.5 + 0.2 * c
    r = np.linalg.norm(d, axis=1)
    p = sizes * rr ** 2 / (r ** 2 + 1e-6)
    assert np.allclose(pw, p / p.sum(), atol=1e-6)
    exp = ((p / p.sum() * np.median(r) / (r + 1e-6))[:, None] * d).sum(0)
    assert np.allclose(torch.cat([out["a"], out["b"]]).numpy(), exp, atol=1e-5)


def test_gravpp_end_to_end_with_dp(tmp_path):
    import json
    import os

    from src.data.data import load_curated, write_synthetic
    from src.run import main as run_one

    # Same small offline config as tests/test_pipeline.py::_cfg, inlined because the Kaggle
    # image ships another top-level package named "tests" that shadows this folder.
    cfg = {"fl": {"rounds": 3, "local_epochs": 1.0}, "dp": {"sample_rate": 0.25},
           "model": {"name": "small_cnn", "pretrained": False}, "optim": {"lr": 0.1}}

    ddir = write_synthetic(str(tmp_path / "d"), n=120)
    data = load_curated(ddir)
    cfg.setdefault("fl", {}).update({"algorithm": "gravpp", "rounds": 2})
    cfg.setdefault("dp", {}).update({"enabled": True, "target_epsilon": 8.0, "sample_rate": 0.25})
    rid = run_one(cfg, ddir, str(tmp_path / "runs"), data=data, device="cpu")
    m = json.load(open(os.path.join(tmp_path, "runs", rid, "metrics.json")))
    assert 7.5 < m["privacy"]["epsilon"] <= 8.0                 # aggregation does not touch the accountant
    h = m["history"][-1]
    assert abs(sum(h["grav_weights"]) - 1) < 1e-4 and len(h["grav_reputation"]) == len(h["grav_weights"])
