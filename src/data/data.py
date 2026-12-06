"""Curated dataset loading and client partitions.

The curated archive (brain_mri_curated_v1.npz) and splits_v1.csv are produced
by notebooks/kaggle/02-dedup-splits and verified by 03-verify-curated.
Row k of every array in the archive corresponds to row k of splits_v1.csv.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]  # label ids 0..3 (D13)
SCENARIOS = ["natural3", "iid_k10", "dir0.1_k10", "dir0.5_k10", "dir5.0_k10",
             "dir0.5_k3", "dir0.5_k5", "dir0.5_k15"]
# Patient-respecting Dirichlet partitions, computed in code from the split units
# (decision D33), named udir<alpha>_k<K>, e.g. udir0.5_k10. No unit crosses clients.
UDIR_SEED = 20261006


def udir_partition(units: np.ndarray, labels: np.ndarray, alpha: float, k: int,
                   seed: int = UDIR_SEED, min_images: int = 20, max_tries: int = 1000) -> np.ndarray:
    """Client id per row, assigning whole units with per-class Dirichlet proportions.

    Each unit takes its majority label. For every class the units of that class
    are shuffled and cut into K consecutive blocks whose unit counts follow
    p ~ Dirichlet(alpha * 1_K). Draws repeat until every client holds at least
    min_images images. The seed is fixed, so the partition is the same for every
    training seed, as for the stored partitions.
    """
    df = pd.DataFrame({"unit": units, "label": labels})
    maj = df.groupby("unit").label.agg(lambda v: v.value_counts().index[0])
    size = df.groupby("unit").size()
    rng = np.random.default_rng(seed)
    for _ in range(max_tries):
        owner = {}
        for c in sorted(maj.unique()):
            us = np.array(sorted(maj.index[maj.values == c]))
            rng.shuffle(us)
            p = rng.dirichlet(alpha * np.ones(k))
            cuts = (np.cumsum(p) * len(us)).round().astype(int)[:-1]
            for j, block in enumerate(np.split(us, cuts)):
                owner.update({u: j for u in block})
        load = np.bincount([owner[u] for u in size.index], weights=size.values, minlength=k)
        if load.min() >= min_images:
            return np.array([owner[u] for u in units])
    raise ValueError(f"No udir partition with {min_images} images per client after {max_tries} draws")


def find_file(root: str, name: str) -> str:
    """Locate a file anywhere below root (Kaggle input mounts vary)."""
    if os.path.isfile(os.path.join(root, name)):
        return os.path.join(root, name)
    hits = glob.glob(os.path.join(root, "**", name), recursive=True)
    if not hits:
        raise FileNotFoundError(f"{name} not found below {root}")
    return sorted(hits)[0]


@dataclass
class Curated:
    x: torch.Tensor          # (N, 1, H, W) float32, standardised
    y: torch.Tensor          # (N,) int64
    masks: np.ndarray        # (N, H, W) uint8, Figshare tumour masks, zeros elsewhere
    splits: pd.DataFrame     # splits_v1.csv, row aligned with x
    mean: float
    std: float

    def idx(self, split: str) -> np.ndarray:
        return np.where(self.splits.split.values == split)[0]

    def clients(self, scenario: str) -> list[np.ndarray]:
        """Indices (into the full arrays) of each client's training images."""
        if scenario == "central":
            return [self.idx("train")]
        tr = self.idx("train")
        if scenario.startswith("udir"):
            alpha, k = scenario[4:].split("_k")
            assign = udir_partition(self.splits.unit.values[tr], self.splits.label_id.values[tr],
                                    float(alpha), int(k))
            return [tr[assign == j] for j in range(int(k))]
        col = self.splits[scenario]
        assign = col.values[tr]
        if pd.isna(assign).any():
            raise ValueError(f"Scenario {scenario} has unassigned training rows")
        assign = assign.astype(int)
        return [tr[assign == k] for k in range(assign.max() + 1)]

    def shadow_clients(self, scenario: str, seed: int, frac: float = 0.5) -> list[np.ndarray]:
        """Training sets of a LiRA shadow model (Step 4.1, D45).

        The pool is train plus test (validation still picks the round, as for the
        targets). Whole units are kept with probability `frac`, so a patient is
        either in or out, matching the patient-disjoint split of the targets.
        natural3 clients follow the source mapping of the stored partition.
        """
        keep = np.flatnonzero(shadow_members(self.splits, seed, frac))
        if scenario == "central":
            return [keep]
        if scenario != "natural3":
            raise ValueError("shadow models support central and natural3 only")
        tr = self.idx("train")
        col = self.splits["natural3"].values
        src = self.splits.source.values
        cmap = {s: int(pd.Series(col[tr][src[tr] == s]).mode()[0]) for s in np.unique(src[tr])}
        assign = np.array([cmap[s] for s in src[keep]])
        return [c for c in (keep[assign == j] for j in range(max(cmap.values()) + 1)) if len(c)]

    def units_of(self, idx: np.ndarray) -> list[np.ndarray]:
        """Group image indices by split unit, units in sorted order (unit-level DP)."""
        u = self.splits.unit.values[idx]
        order = np.argsort(u, kind="stable")
        idx, u = np.asarray(idx)[order], u[order]
        cut = np.flatnonzero(np.diff(u)) + 1
        return np.split(idx, cut)


def shadow_members(splits: pd.DataFrame, seed: int, frac: float = 0.5) -> np.ndarray:
    """Boolean mask over all rows: rows of the train+test pool whose unit is kept."""
    pool = np.isin(splits.split.values, ["train", "test"])
    units = np.unique(splits.unit.values[pool])
    rng = np.random.default_rng(1_000_003 + int(seed))
    kept = units[rng.random(len(units)) < frac]
    return pool & np.isin(splits.unit.values, kept)


def load_curated(data_dir: str, device: str | torch.device = "cpu",
                 npz_name: str = "brain_mri_curated_v1.npz",
                 splits_name: str = "splits_v1.csv") -> Curated:
    d = np.load(find_file(data_dir, npz_name), allow_pickle=False)
    sp = pd.read_csv(find_file(data_dir, splits_name))
    ids = d["image_ids"].astype(str)
    if len(ids) != len(sp) or not (ids == np.asarray(sp.image_id.tolist(), dtype=str)).all():
        raise ValueError("Archive rows are not aligned with splits_v1.csv")
    labels = d["labels"].astype(np.int64)
    if not (labels == sp.label_id.values).all():
        raise ValueError("Archive labels disagree with splits_v1.csv")

    imgs = d["images"].astype(np.float32) / 255.0
    tr = sp.split.values == "train"
    # Normalisation constants from the training split only, so validation and
    # test pixels never influence preprocessing.
    mean, std = float(imgs[tr].mean()), float(imgs[tr].std())
    x = torch.from_numpy((imgs - mean) / std).unsqueeze(1).to(device)
    y = torch.from_numpy(labels).to(device)
    return Curated(x=x, y=y, masks=d["masks"], splits=sp, mean=mean, std=std)


def make_synthetic(n: int = 160, size: int = 128, seed: int = 0,
                   unit_size: int = 1) -> tuple[dict, pd.DataFrame]:
    """Tiny fake archive with the real schema, for CPU tests and smoke runs."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 4, n)
    imgs = rng.integers(0, 60, (n, size, size)).astype(np.uint8)
    boxes = []
    for k, c in enumerate(labels):           # class-dependent square size, learnable by a GAP model
        h = 8 + 14 * c
        r0, c0 = rng.integers(0, size - h, 2)
        imgs[k, r0:r0 + h, c0:c0 + h] = 200
        boxes.append((r0, c0, h))
    masks = np.zeros_like(imgs)
    split = rng.choice(["train", "val", "test"], n, p=[0.6, 0.2, 0.2])
    source = rng.choice(["figshare", "sartaj", "br35h"], n)
    for k, (r0, c0, h) in enumerate(boxes):  # Figshare tumour images carry a mask of their square
        if source[k] == "figshare" and labels[k] != 2:
            masks[k, r0:r0 + h, c0:c0 + h] = 1
    sp = pd.DataFrame({
        "image_id": [f"syn:{k}" for k in range(n)], "source": source,
        "relpath": [f"{k}.png" for k in range(n)], "label": [CLASSES[c] for c in labels],
        "label_id": labels, "patient_id": "", "unit": np.arange(n) // unit_size, "split": split})
    tr = np.where(split == "train")[0]
    for k, s in enumerate(SCENARIOS):
        col = np.full(n, np.nan)
        nc = {"natural3": 3, "dir0.5_k3": 3, "dir0.5_k5": 5, "dir0.5_k15": 15}.get(s, 10)
        nc = min(nc, len(tr))
        col[tr] = np.arange(len(tr)) % nc
        sp[s] = pd.array(col, dtype="Int64")
    arch = dict(images=imgs, masks=masks, labels=labels.astype(np.int8),
                image_ids=np.asarray(sp.image_id.tolist(), dtype=str))
    return arch, sp


def write_synthetic(out_dir: str, **kw) -> str:
    os.makedirs(out_dir, exist_ok=True)
    arch, sp = make_synthetic(**kw)
    np.savez_compressed(os.path.join(out_dir, "brain_mri_curated_v1.npz"), **arch)
    sp.to_csv(os.path.join(out_dir, "splits_v1.csv"), index=False)
    return out_dir


# ---------- Phase 7: person units (D81) and synthetic canary patients (Step 7.6, D85) ----------

STEM = r"^(MR\d+)[A-Z]$"


def person_units(splits: pd.DataFrame) -> np.ndarray:
    """Connected components of v1 units and Figshare id stems (D81), as dense ids in first-seen order.

    D18 merged some recorded ids into one v1 unit, and an id stem (an id without its trailing letter) may hold
    several v1 units; a person is a component of both groupings. Rows without a patient id keep their v1 unit."""
    unit = splits.unit.values
    stem = splits.patient_id.fillna("").astype(str).str.replace(STEM, r"\1", regex=True).values
    parent = {}

    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for u, s in zip(unit, stem):
        if s:
            ra, rb = find(("u", u)), find(("s", s))
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    roots = [find(("u", u)) for u in unit]
    return pd.factorize(pd.Series([str(r) for r in roots]))[0]


def with_units(data: "Curated", units: np.ndarray) -> "Curated":
    """A shallow copy of data whose splits carry other units (the tensors are shared, not copied)."""
    sp = data.splits.copy()
    sp["unit_v1"] = sp.unit.values
    sp["unit"] = np.asarray(units)
    return Curated(x=data.x, y=data.y, masks=data.masks, splits=sp, mean=data.mean, std=data.std)


def canary_images(n: int, k: int, seed: int, size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """n synthetic canary patients of k slices each, uint8 (n * k, size, size), and a random label per patient.

    Each patient is a textured ellipse with its own shape, position and texture; its slices share them and
    differ by a small smooth perturbation, as neighbouring slices do. Labels are uniform over the four classes
    and unrelated to the image, so a model can only fit a canary by memorising it."""
    from scipy.ndimage import gaussian_filter
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    imgs, labels = [], rng.integers(0, len(CLASSES), n)
    for _ in range(n):
        a, b = rng.uniform(0.25, 0.42, 2) * size
        cx, cy = rng.uniform(0.42, 0.58, 2) * size
        base = gaussian_filter(rng.normal(size=(size, size)), rng.uniform(1.5, 4.0))
        for j in range(k):
            f = base + 0.15 * base.std() * gaussian_filter(rng.normal(size=(size, size)), 3.0)
            f = (f - f.min()) / (f.max() - f.min())
            m = ((xx - cx - j) / a) ** 2 + ((yy - cy) / (b * (1 - 0.02 * j))) ** 2 < 1
            imgs.append((m * (25 + 220 * f)).astype(np.uint8))
    return np.stack(imgs), labels


def add_canaries(data: "Curated", clients: list[np.ndarray], spec: dict, include_seed: int
                 ) -> tuple["Curated", list[np.ndarray], pd.DataFrame]:
    """Append the canary patients of spec to data and the included ones to the clients' training sets.

    spec: n patients, k slices, seed (images, labels and client of each canary), p inclusion probability.
    Inclusion is drawn independently per patient from include_seed (the training seed), so each target run has
    its own draw while the canaries stay the same. Canary rows have split 'canary', so validation, test and
    the reported metrics never see them; each canary patient is one new unit."""
    n, k, p = int(spec["n"]), int(spec["k"]), float(spec.get("p", 0.5))
    imgs, lab = canary_images(n, k, int(spec["seed"]))
    owner = np.random.default_rng(int(spec["seed"]) + 1).integers(0, len(clients), n)
    inc = np.random.default_rng(1_000_033 + int(include_seed)).random(n) < p
    x = torch.from_numpy((imgs.astype(np.float32) / 255.0 - data.mean) / data.std).unsqueeze(1).to(data.x.device)
    yv = torch.from_numpy(np.repeat(lab, k).astype(np.int64)).to(data.y.device)
    n0 = len(data.splits)
    base_unit = int(np.max(data.splits.unit.values)) + 1
    rows = pd.DataFrame({"image_id": [f"canary:{c}:{j}" for c in range(n) for j in range(k)],
                         "source": "canary", "label": [CLASSES[lab[c]] for c in range(n) for _ in range(k)],
                         "label_id": np.repeat(lab, k), "patient_id": "", "unit": base_unit + np.repeat(np.arange(n), k),
                         "split": "canary"})
    sp = pd.concat([data.splits, rows], ignore_index=True)
    if "unit_v1" in data.splits:
        sp.loc[n0:, "unit_v1"] = sp.loc[n0:, "unit"].values
    new = Curated(x=torch.cat([data.x, x]), y=torch.cat([data.y, yv]),
                  masks=np.concatenate([data.masks, np.zeros((n * k,) + data.masks.shape[1:], data.masks.dtype)]),
                  splits=sp, mean=data.mean, std=data.std)
    rows_of = n0 + np.arange(n * k).reshape(n, k)
    out = [np.concatenate([c] + [rows_of[i] for i in np.flatnonzero(inc & (owner == j))]).astype(np.int64)
           for j, c in enumerate(clients)]
    table = pd.DataFrame({"canary": np.repeat(np.arange(n), k), "slice": np.tile(np.arange(k), n),
                          "row": rows_of.ravel(), "label_id": np.repeat(lab, k), "client": np.repeat(owner, k),
                          "included": np.repeat(inc, k)})
    return new, out, table
