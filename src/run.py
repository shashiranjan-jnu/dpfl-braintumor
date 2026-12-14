"""Single run: one resolved config -> one folder results/runs/<run_id>/.

    python -m src.run --config configs/experiments/smoke.yaml \
        --data-dir /kaggle/input/brain-mri-curated-v1 --out results/runs

Files written, metrics.json last so that its presence marks a finished run:
    config.yaml       resolved configuration
    env.json          git commit, versions, device, timing, privacy parameters
    log.txt           progress log
    predictions.csv   test-set softmax outputs of the selected model
    metrics.json      history, test metrics (best-val and last round), privacy
The selected model weights go to <run_dir>/model_best.pt, which .gitignore excludes.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml

from src.data.data import add_canaries, load_curated, person_units, with_units
from src.fl.federated import Cfg, train
from src.privacy import dp as dpm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def deep_update(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        out[k] = deep_update(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def resolve(cfg: dict) -> dict:
    base = yaml.safe_load(open(os.path.join(ROOT, "configs", "base.yaml")))
    return deep_update(base, cfg)


def run_id(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


def clean(o):
    """Strict JSON: NaN -> null, infinity -> the string "inf"."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        o = float(o)
        if np.isnan(o):
            return None
        if np.isinf(o):
            return "inf" if o > 0 else "-inf"
    if isinstance(o, np.integer):
        return int(o)
    return o


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def to_cfg(c: dict, sigma: float) -> Cfg:
    return Cfg(algorithm=c["fl"]["algorithm"], rounds=c["fl"]["rounds"],
               local_epochs=c["fl"]["local_epochs"], mu=c["fl"]["mu"],
               lr=c["optim"]["lr"], momentum=c["optim"]["momentum"],
               weight_decay=c["optim"]["weight_decay"], sample_rate=c["dp"]["sample_rate"],
               hflip=c["data"]["hflip"], dp=c["dp"]["enabled"], sigma=sigma,
               clip_norm=c["dp"]["clip_norm"], max_physical_batch=c["dp"]["max_physical_batch"],
               seed=c["train"]["seed"], model=c["model"]["name"],
               pretrained=c["model"]["pretrained"], width=c["model"].get("width", 16),
               grad_clip=c["optim"].get("grad_clip"), schedule=c["optim"].get("schedule", "none"),
               unit_level=c["dp"].get("unit", "record") == "unit",
               scaffold_c=c["fl"].get("scaffold_c", "uniform"),
               weight_noise=float(c["fl"].get("weight_noise", 0.0) or 0.0),
               slice_cap=(int(c["dp"]["slice_cap"]) if c["dp"].get("slice_cap") is not None else None),
               grav_gamma=float(c["fl"].get("grav_gamma", 2.0)), grav_beta=float(c["fl"].get("grav_beta", 0.8)),
               grav_eps=float(c["fl"].get("grav_eps", 1e-6)))


def main(cfg_in: dict, data_dir: str, out_root: str, data=None, device=None, force=False) -> str:
    cfg = resolve(cfg_in)
    rid = run_id(cfg)
    rdir = os.path.join(out_root, rid)
    if os.path.exists(os.path.join(rdir, "metrics.json")) and not force:
        print(f"[skip] {rid} already finished")
        return rid
    os.makedirs(rdir, exist_ok=True)
    logf = open(os.path.join(rdir, "log.txt"), "w")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line)
        logf.write(line + "\n")
        logf.flush()

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if cfg["train"].get("deterministic", True):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    if data is None:
        data = load_curated(data_dir, device)

    mode = cfg["fl"]["mode"]
    # Phase 7 person units (D81, D85): data.units "person" makes each component of v1 units and Figshare id
    # stems one unit, for unit-level sampling, slice caps, shadow membership and per-patient accounting.
    # Optional key, absent from base.yaml, so earlier run_ids are unchanged.
    units_kind = cfg["data"].get("units")
    if units_kind is not None:
        if units_kind != "person":
            raise ValueError(f"data.units must be person, got {units_kind}")
        data = with_units(data, person_units(data.splits))
    shadow = cfg["data"].get("shadow")       # optional key, absent from base.yaml (D45)
    if shadow is not None:
        if mode == "local" or (cfg["dp"].get("unit", "record") == "unit" and mode != "central"):
            raise ValueError("shadow models support central runs and federated record-level runs only")
        clients = data.shadow_clients("central" if mode == "central" else cfg["data"]["scenario"],
                                      int(shadow["seed"]), float(shadow.get("frac", 0.5)))
    elif mode == "central":
        clients = data.clients("central")
    elif mode == "local":
        clients = [data.clients(cfg["data"]["scenario"])[cfg["fl"]["local_client"]]]
    else:
        clients = data.clients(cfg["data"]["scenario"])

    # Phase 7 trim (D69): data.train_drop lists training images removed once before training, so that no unit
    # exceeds k_max slices. Optional key, absent from base.yaml, so earlier run_ids are unchanged.
    drop_file = cfg["data"].get("train_drop")
    if drop_file:
        path = drop_file if os.path.isabs(drop_file) else os.path.join(ROOT, drop_file)
        dropped = set(pd.read_csv(path).image_id)
        ids = data.splits.image_id.values
        clients = [k[~np.isin(ids[k], list(dropped))] for k in clients]

    # Step 7.7 data-fraction controls (D87): data.train_fraction {frac, seed} keeps a seeded fraction of each
    # client's training units (whole persons when data.units is person). Optional key, absent from base.yaml.
    frac_spec = cfg["data"].get("train_fraction")
    if frac_spec is not None:
        rng = np.random.default_rng(1_000_037 + int(frac_spec["seed"]))
        kept = []
        for k in clients:
            us = np.unique(data.splits.unit.values[k])
            n_keep = max(1, int(round(float(frac_spec["frac"]) * len(us))))
            keep_u = rng.choice(us, n_keep, replace=False)
            kept.append(k[np.isin(data.splits.unit.values[k], keep_u)])
        clients = kept

    # Step 7.6 canaries (D85): synthetic canary patients, each included with probability p, drawn per training
    # seed. Optional key, absent from base.yaml.
    canary_spec = cfg["data"].get("canaries")
    canary_table = None
    if canary_spec is not None:
        if shadow is not None:
            raise ValueError("canaries are not defined for shadow models")
        data, clients, canary_table = add_canaries(data, clients, canary_spec, int(cfg["train"]["seed"]))

    # Unit-level DP (D33). The key is optional and absent from base.yaml, so the
    # run_id of every record-level run stays unchanged.
    unit = cfg["dp"].get("unit", "record")
    if unit not in ("record", "unit"):
        raise ValueError(f"dp.unit must be record or unit, got {unit}")
    scen = cfg["data"]["scenario"]
    if unit == "unit" and cfg["dp"]["enabled"] and mode == "federated" and scen.startswith(("iid", "dir")):
        raise ValueError(f"Unit-level DP is not allowed on {scen}, whose stored partition splits "
                         "patients across clients (D33). Use natural3 or a udir partition.")
    client_units = [data.units_of(k) for k in clients] if unit == "unit" else None
    # A unit split across m clients is released by m mechanisms, so its
    # privacy loss composes over m clients (same sigma, q, steps).
    owners = {}
    for j, k in enumerate(clients):
        for u in np.unique(data.splits.unit.values[k]):
            owners[u] = owners.get(u, 0) + 1
    m_max = max(owners.values()) if owners else 1

    tmp = to_cfg(cfg, 0.0)
    steps = cfg["fl"]["rounds"] * tmp.local_steps
    q, delta = cfg["dp"]["sample_rate"], cfg["dp"]["delta"]
    sigma, eps = 0.0, float("inf")
    if cfg["dp"]["enabled"]:
        nm = cfg["dp"]["noise_multiplier"]
        sigma = nm if nm is not None else dpm.calibrate_sigma(
            cfg["dp"]["target_epsilon"], q, steps, delta, cfg["dp"]["accountant"])
        eps = dpm.epsilon_opacus(sigma, q, steps, delta, cfg["dp"]["accountant"])
    c = to_cfg(cfg, sigma)
    acc = cfg["dp"]["accountant"]
    # Epsilon of the guarantee actually stated in the paper:
    #  unit_epsilon_worst  unit-level runs, worst unit, composed over the m_max clients holding it
    #  epsilon_if_k_runs   cost of choosing among k candidate runs on validation data (D33),
    #                      since every candidate was trained on the same private records
    wn = float(cfg["fl"].get("weight_noise", 0.0) or 0.0)
    if wn > 0 and cfg["dp"]["enabled"]:
        raise ValueError("fl.weight_noise is a comparator for non-DP runs only")
    cap = cfg["dp"].get("slice_cap")
    if cap is not None and (unit != "record" or not cfg["dp"]["enabled"]):
        raise ValueError("dp.slice_cap needs record-level DP")
    extra = {"unit": unit, "units_max_clients": int(m_max),
             "n_units": [int(len(u)) for u in client_units] if client_units else None}
    if wn > 0:
        extra["weight_noise"] = wn
        extra["mechanism"] = "unclipped weight noise, no formal guarantee"
    if cfg["dp"]["enabled"] and sigma > 0:
        extra["unit_epsilon_worst"] = (dpm.epsilon_opacus(sigma, q, steps * m_max, delta, acc)
                                       if unit == "unit" else None)
        m_eff = m_max if unit == "unit" else 1
        extra["epsilon_if_k_runs"] = {str(k): dpm.epsilon_opacus(sigma, q, steps * m_eff * k, delta, acc)
                                      for k in (2, 3)}
        if unit == "record" and (cap is not None or drop_file):
            # Per-patient epsilon of the worst unit (D68): its slices at each client that holds it, composed over
            # those clients, with the shift capped at m slices per step.
            from src.privacy import patient_accounting as pa
            ks_by_unit = {}
            for k in clients:
                for u, n in zip(*np.unique(data.splits.unit.values[k], return_counts=True)):
                    ks_by_unit.setdefault(u, []).append(int(n))
            worst = max(ks_by_unit.values(), key=lambda ks: (max(ks), len(ks)))
            pe, how = pa.epsilon(sigma, worst, None if cap is None else int(cap), q, steps, delta)
            extra.update({"slice_cap": None if cap is None else int(cap), "k_max_present": int(max(worst)),
                          "patient_epsilon_worst": pe, "patient_epsilon_method": how})

    yaml.safe_dump(cfg, open(os.path.join(rdir, "config.yaml"), "w"), sort_keys=False)
    env = {"run_id": rid, "git_commit": git_commit(), "python": platform.python_version(),
           "torch": torch.__version__, "device": str(device),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "kaggle_image": os.environ.get("KAGGLE_DOCKER_IMAGE"), "argv": sys.argv,
           "n_clients": len(clients), "client_sizes": [int(len(k)) for k in clients],
           "local_steps": c.local_steps, "total_steps_per_client": steps,
           "sample_rate": q, "sigma": sigma, "delta": delta, "epsilon_spent": eps,
           "expected_batch_per_client": [round(q * len(k), 2) for k in clients], **extra}
    log(f"run {rid} mode {mode} algo {c.algorithm} clients {env['client_sizes']} "
        f"steps/client {steps} sigma {sigma:.4f} eps {eps:.3f} unit {unit} m_max {m_max}")

    xai_spec = cfg["train"].get("xai")       # Step 7.7 (D87), optional key absent from base.yaml
    hook = None
    if xai_spec is not None:
        from src.xai.rounds import RoundXAI
        hook = RoundXAI(data, per_round=bool(xai_spec.get("per_round", False)), last=int(xai_spec.get("last", 10)),
                        rounds=int(cfg["fl"]["rounds"]))
    t0 = time.time()
    res = train(data, clients, c, log, client_units=client_units, round_hook=hook)
    env["train_seconds"] = round(time.time() - t0, 1)
    json.dump(clean(env), open(os.path.join(rdir, "env.json"), "w"), indent=2)

    ti = res["test_index"]
    pred = pd.DataFrame(res["pred_best"].round(5), columns=["p_glioma", "p_meningioma",
                                                             "p_notumor", "p_pituitary"])
    pred.insert(0, "y", data.y[torch.as_tensor(ti, device=data.y.device)].cpu().numpy())
    pred.insert(0, "image_id", data.splits.image_id.values[ti])
    pred.to_csv(os.path.join(rdir, "predictions.csv"), index=False)
    torch.save(res["model_state_best"], os.path.join(rdir, "model_best.pt"))

    if hook is not None:
        from src.models.models import build_model
        bm = build_model(c.model, 4, False, c.width).to(data.x.device)
        bm.load_state_dict({k: v.to(data.x.device) for k, v in res["model_state_best"].items()})
        np.savez_compressed(os.path.join(rdir, "xai_v2.npz"), **hook.finish(bm))

    if canary_table is not None:
        from src.models.models import build_model
        model = build_model(c.model, 4, False, c.width).to(data.x.device)
        model.load_state_dict({k: v.to(data.x.device) for k, v in res["model_state_best"].items()})
        model.eval()
        with torch.no_grad():
            rows = torch.as_tensor(np.array(canary_table.row.values), device=data.x.device)
            z = torch.cat([model(data.x[rows[s:s + 256]]).float() for s in range(0, len(rows), 256)]).cpu().numpy()
        lab = canary_table.label_id.values
        zs = z - z.max(1, keepdims=True)
        logp = zs - np.log(np.exp(zs).sum(1, keepdims=True))
        canary_table = canary_table.assign(**{f"z{j}": z[:, j].round(5) for j in range(z.shape[1])},
                                           loss=(-logp[np.arange(len(lab)), lab]).round(6))
        canary_table.drop(columns="row").to_csv(os.path.join(rdir, "canaries.csv"), index=False)
        extra["canaries"] = {"n": int(canary_table.canary.nunique()),
                             "included": int(canary_table.groupby("canary").included.first().sum()),
                             "k": int(canary_spec["k"])}

    metrics = {"run_id": rid, "best_round": res["best_round"], "diverged": res["diverged"],
               "train_acc_best": res["train_acc_best"],
               "test_best": res["test_best"], "test_last": res["test_last"],
               "test_best_by_source": res["test_best_by_source"],
               "privacy": {"enabled": cfg["dp"]["enabled"], "epsilon": eps, "delta": delta,
                           "sigma": sigma, "q": q, "steps": steps,
                           "clip_norm": cfg["dp"]["clip_norm"], **extra},
               "history": res["history"], "train_seconds": env["train_seconds"]}
    json.dump(clean(metrics), open(os.path.join(rdir, "metrics.json"), "w"), indent=2)
    tb = res["test_best"]
    log(f"done {rid} best_round {res['best_round']} test_acc {tb['accuracy']:.4f} "
        f"bal_acc {tb['balanced_accuracy']:.4f} ece {tb['ece']:.4f} "
        f"train_acc {res['train_acc_best']:.4f} {env['train_seconds']}s")
    logf.close()
    return rid


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "runs"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    main(yaml.safe_load(open(a.config)) or {}, a.data_dir, a.out, force=a.force)
