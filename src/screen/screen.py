"""Augmentation-invariant duplicate screening, levels L0 to L4 (Step 7.2, D76).

A level is a family of transformations that can turn one image into a copy of another. Each level has a matcher
whose score is the best normalised cross-correlation (NCC) over that family, and a threshold calibrated so that the
false-match rate on hard different-patient pairs is 0.1% (protocol_v2.yaml, screening). The families are nested,
so the scores are ordered: s_L1 <= s_L2 <= s_L3 for every pair.

    L0  exact        identical 128 x 128 uint8 arrays (SHA-1 of the bytes)
    L1  preprocessing NCC of 64 x 64 box-averaged images (the v1 measure, D32), no geometric search
    L2  dihedral     maximum NCC over the 8 elements of the dihedral group D4 (rotations by 90 degrees and flips)
    L3  geometric    maximum over D4 x rotation (-10 to 10 degrees, step 2) x zoom (0.9 to 1.375, geometric
                     steps) x translation (up to 16 pixels at 64 x 64), the correlation of zero-padded images
    L4  photometric  the L3 search on rank-normalised images, which removes any monotone intensity change (gamma,
                     histogram equalisation; CLAHE only approximately)

L0 to L2 are applied to all pairs (matrix products). L3 and L4 are applied to a shortlist: each image's k nearest
images by cosine similarity of D4-averaged ResNet-18 ImageNet features (invariant to D4 by construction). Measured
recall therefore includes the loss from the shortlist, which is reported separately.

The zoom range reaches 1/0.8 = 1.25 times 1.1 because an L3 copy may be cropped to 80% of its side and then scaled
by up to 1.1. A crop off centre, a translation and the zoom together move the content by at most about 22.5% of
the side (14.4 pixels at 64), so the shift window is 16 pixels and images are zero-padded to 80.
"""
from __future__ import annotations

import hashlib
import io
import math
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

LEVELS = ["L0", "L1", "L2", "L3", "L4"]


# ---------- basic image operations ----------

def to64(x: np.ndarray) -> np.ndarray:
    """(N, 128, 128) uint8 -> (N, 64, 64) float32 by 2 x 2 averaging, as scripts/ncc_check.py (v1)."""
    x = np.asarray(x, np.float32)
    return x.reshape(len(x), 64, 2, 64, 2).mean((2, 4))


def standardise(t: torch.Tensor) -> torch.Tensor:
    """Zero mean and unit norm over the last two axes, so a sum of products is an NCC. Flat images give zeros."""
    t = t - t.mean((-2, -1), keepdim=True)
    n = t.pow(2).sum((-2, -1), keepdim=True).sqrt()
    return t / torch.where(n > 0, n, torch.ones_like(n))


def d4(t: torch.Tensor) -> torch.Tensor:
    """(..., H, W) -> (..., 8, H, W): identity first, then rotations by 90, 180, 270 and the four reflections."""
    out = [torch.rot90(t, k, (-2, -1)) for k in range(4)]
    f = torch.flip(t, (-1,))
    out += [torch.rot90(f, k, (-2, -1)) for k in range(4)]
    return torch.stack(out, -3)


def rank_normalise(x: np.ndarray, blur: float = 1.0, bg: float = 0.05) -> np.ndarray:
    """Per image: Gaussian blur (sigma in pixels), then background (within bg of the range above the minimum) -> 0
    and every other pixel -> its rank / count in (0, 1], ties sharing their mean rank.

    A strictly increasing intensity map (gamma, histogram equalisation) leaves the ranks unchanged, apart from pixels
    it moves across the background band; the blur keeps noise and compression artefacts from reordering pixels of
    nearly equal intensity. CLAHE is local and therefore removed only approximately."""
    from scipy.ndimage import gaussian_filter
    from scipy.stats import rankdata
    out = np.zeros(np.shape(x), np.float32)
    for i, a in enumerate(np.asarray(x, np.float64)):
        b = gaussian_filter(a, blur) if blur else a
        fg = b > b.min() + bg * (b.max() - b.min())
        if fg.any():
            out[i][fg] = rankdata(b[fg]) / fg.sum()
    return out


def sha1_keys(images: np.ndarray) -> np.ndarray:
    return np.array([hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest() for a in images])


# ---------- L1 and L2 on all pairs ----------

def best_match(x64: np.ndarray, allowed: np.ndarray | None = None, chunk: int = 256,
               dihedral: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """For each image i, the highest score over images j with allowed[i, j] (default j != i) and its index.

    dihedral=False gives the L1 score (plain NCC), True the L2 score (maximum over D4 applied to j).
    `allowed` may be a callable (rows) -> bool matrix to avoid building an N x N array."""
    z = standardise(torch.from_numpy(np.asarray(x64, np.float32)))
    n = len(z)
    flat = z.reshape(n, -1)
    zz = d4(z).reshape(n, 8, -1) if dihedral else flat[:, None, :]
    best = np.full(n, -np.inf, np.float32)
    arg = np.full(n, -1, np.int64)
    for s in range(0, n, chunk):
        a = flat[s:s + chunk]
        sc = torch.einsum("ip,jgp->ijg", a, zz).amax(-1).numpy()
        rows = np.arange(s, min(s + chunk, n))
        mask = allowed(rows) if callable(allowed) else (
            allowed[rows] if allowed is not None else np.ones((len(rows), n), bool))
        mask = mask.copy()
        mask[np.arange(len(rows)), rows] = False
        sc = np.where(mask, sc, -np.inf)
        arg[rows] = sc.argmax(1)
        best[rows] = sc[np.arange(len(rows)), arg[rows]]
    return best, arg


def pair_scores_l12(a64: np.ndarray, b64: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise L1 and L2 scores of pairs (a[i], b[i])."""
    za = standardise(torch.from_numpy(np.asarray(a64, np.float32))).flatten(1)
    zb = standardise(torch.from_numpy(np.asarray(b64, np.float32)))
    g = d4(zb).flatten(2)                                       # (n, 8, P)
    s = torch.einsum("ip,igp->ig", za, g).numpy()
    return s[:, 0], s.max(1)


# ---------- L3 and L4: search over D4 x rotation x zoom x translation ----------

@dataclass
class Search:
    rotations: tuple = tuple(range(-10, 11, 2))
    zoom_lo: float = 0.9
    zoom_hi: float = 1.375
    zoom_step: float = 1.05
    max_shift: int = 16
    size: int = 64
    zooms: tuple = field(init=False)

    def __post_init__(self):
        lo = round(math.log(self.zoom_lo) / math.log(self.zoom_step))
        hi = math.ceil(math.log(self.zoom_hi) / math.log(self.zoom_step))
        self.zooms = tuple(float(self.zoom_step ** k) for k in range(lo, hi + 1))   # includes 1.0 exactly
        th = []
        for r in self.rotations:
            for zm in self.zooms:
                c, s = math.cos(math.radians(r)) / zm, math.sin(math.radians(r)) / zm
                th.append([[c, -s, 0.0], [s, c, 0.0]])
        self.theta = torch.tensor(th, dtype=torch.float32)
        self.identity = self.rotations.index(0) * len(self.zooms) + self.zooms.index(1.0)
        self.pad = self.size + self.max_shift
        self.grid = F.affine_grid(self.theta, (len(th), 1, self.size, self.size), align_corners=False)

    @property
    def n_variants(self) -> int:
        return 8 * len(self.theta)

    def variants(self, a: torch.Tensor) -> torch.Tensor:
        """(H, W) raw intensities -> (8, G, H, W) standardised variants (D4 first, then rotation and zoom)."""
        g = len(self.theta)
        x = d4(a)[:, None].repeat_interleave(g, 0)              # (8G, 1, H, W), D4 index major
        v = F.grid_sample(x, self.grid.repeat(8, 1, 1, 1), mode="bilinear", padding_mode="zeros",
                          align_corners=False)
        return standardise(v[:, 0]).reshape(8, g, self.size, self.size)

    def _fft(self, t: torch.Tensor) -> torch.Tensor:
        return torch.fft.rfft2(t, s=(self.pad, self.pad))

    def scores(self, a: np.ndarray | torch.Tensor, B: np.ndarray | torch.Tensor, chunk: int = 4) -> dict:
        """Scores of query a (64 x 64) against candidates B (K, 64, 64).

        The score at a shift is the NCC over the overlap of the two frames (masked NCC, Padfield 2012), so content
        that a translation moves out of the frame does not count against a copy. Pixels that a rotation or zoom
        brings in from outside the query frame are zeros, as in a copy made the same way. With shifts of at most
        16 pixels the overlap is never below (48/64)^2 = 56% of the frame. At zero shift the overlap is the whole
        frame, so l1 and l2 equal the plain NCC of pair_scores_l12.

        Returns arrays of length K: l1 (identity, no shift), l2 (D4, no shift) and l3 (full search) and, for l3,
        the arg-max transform (D4 index, rotation-zoom index, shift index)."""
        a = torch.as_tensor(np.asarray(a, np.float32))
        B = standardise(torch.as_tensor(np.asarray(B, np.float32)))
        va = self.variants(a)                                     # (8, G, H, W), standardised over the frame
        P, m, K = self.pad, self.max_shift, len(B)
        idx = torch.cat([torch.arange(0, m + 1), torch.arange(P - m, P)])   # shifts 0..m, -m..-1

        def corr(fx, fy):                                         # sum_x x(x) y(x + t), restricted to the window
            return torch.fft.irfft2(torch.conj(fx) * fy, s=(P, P))[..., idx][..., idx, :]

        one = self._fft(torch.ones(self.size, self.size))
        fb, fb2 = self._fft(B), self._fft(B * B)
        n = corr(one, one)                                        # overlap size per shift
        sb, sbb = corr(one, fb), corr(one, fb2)                   # (K, w, w)
        vb = (sbb - sb * sb / n).clamp_min(1e-12)
        l3 = torch.full((K,), -float("inf"))
        arg = torch.zeros((K, 3), dtype=torch.long)
        l1 = torch.zeros(K)
        l2 = torch.full((K,), -float("inf"))
        for s in range(0, 8, chunk):                              # chunk over D4 to bound memory
            v = va[s:s + chunk]
            fa = self._fft(v)
            sa, saa = corr(fa, one), corr(self._fft(v * v), one)  # (c, G, w, w)
            va_ = (saa - sa * sa / n).clamp_min(1e-12)
            sab = corr(fa[:, :, None], fb[None, None])            # (c, G, K, w, w)
            c = (sab - sa[:, :, None] * sb[None, None] / n) / torch.sqrt(va_[:, :, None] * vb[None, None])
            zero = c[..., 0, 0]                                   # (c, G, K) no shift
            if s == 0:
                l1 = zero[0, self.identity]
            l2 = torch.maximum(l2, zero[:, self.identity].amax(0))
            flat = c.permute(2, 0, 1, 3, 4).reshape(K, -1)
            best, i = flat.max(1)
            better = best > l3
            l3 = torch.where(better, best, l3)
            w2 = c.shape[3] * c.shape[4]
            arg[better, 0] = i[better] // (c.shape[1] * w2) + s
            arg[better, 1] = (i[better] // w2) % c.shape[1]
            arg[better, 2] = i[better] % w2
        return {"l1": l1.numpy(), "l2": l2.numpy(), "l3": l3.numpy(), "arg": arg.numpy()}


# ---------- shortlist ----------

_NET = {}


def _resnet():
    if "r18" not in _NET:
        from torchvision.models import ResNet18_Weights, resnet18
        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        net.fc = torch.nn.Identity()
        _NET["r18"] = net.eval()
    return _NET["r18"]


def features(x128: np.ndarray, backbone: str = "resnet18", batch: int = 64) -> np.ndarray:
    """D4-averaged, L2-normalised global features of (N, 128, 128) uint8 images.

    resnet18: ImageNet weights (torchvision), global average pool, 512 dimensions. pixels: 32 x 32 box-averaged
    standardised pixels, used by the tests so that no weights are downloaded."""
    x = torch.from_numpy(np.asarray(x128, np.float32) / 255.0)
    if backbone == "pixels":
        t = x.reshape(len(x), 32, 4, 32, 4).mean((2, 4))
        f = standardise(d4(t)).flatten(2).mean(1)
    else:
        net = _resnet()
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        out = []
        with torch.no_grad():
            for s in range(0, len(x), batch):
                v = d4(x[s:s + batch]).flatten(0, 1)[:, None].repeat(1, 3, 1, 1)
                out.append(net((v - mean) / std).reshape(-1, 8, 512).mean(1))
        f = torch.cat(out)
    return F.normalize(f, dim=1).numpy()


def shortlist(fq: np.ndarray, fdb: np.ndarray, k: int, allowed=None, chunk: int = 512) -> np.ndarray:
    """Indices (len(fq), k) of the k most similar database rows, restricted by allowed(rows) when given."""
    out = np.full((len(fq), k), -1, np.int64)
    for s in range(0, len(fq), chunk):
        sim = fq[s:s + chunk] @ fdb.T
        if allowed is not None:
            sim = np.where(allowed(np.arange(s, min(s + chunk, len(fq)))), sim, -np.inf)
        kk = min(k, sim.shape[1])
        part = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
        order = np.argsort(-np.take_along_axis(sim, part, 1), axis=1)
        top = np.take_along_axis(part, order, 1)
        valid = np.isfinite(np.take_along_axis(sim, top, 1))
        out[s:s + chunk, :kk] = np.where(valid, top, -1)
    return out


# ---------- synthetic copies (positives) ----------

def _jpeg(a: np.ndarray, q: int) -> np.ndarray:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "JPEG", quality=int(q))
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("L"))


def _resize(a: np.ndarray, side: int, flt) -> np.ndarray:
    from PIL import Image
    return np.asarray(Image.fromarray(a).resize((side, side), flt))


def perturb_l1(a: np.ndarray, rng: np.random.Generator, p: dict) -> np.ndarray:
    """Preprocessing differences: resampling through another size, linear intensity change, noise, JPEG."""
    from PIL import Image
    filters = [Image.NEAREST, Image.BILINEAR, Image.BICUBIC, Image.LANCZOS, Image.BOX]
    side = int(rng.integers(p["resample_side"][0], p["resample_side"][1] + 1))
    x = _resize(_resize(a, side, filters[rng.integers(len(filters))]), a.shape[0], filters[rng.integers(len(filters))])
    x = x.astype(np.float32) * rng.uniform(*p["contrast"]) + rng.uniform(*p["brightness"])
    x = x + rng.normal(0, rng.uniform(0, p["noise_sd"]), x.shape)
    x = np.clip(np.round(x), 0, 255).astype(np.uint8)
    return _jpeg(x, rng.integers(p["jpeg_quality"][0], p["jpeg_quality"][1] + 1))


def apply_d4(a: np.ndarray, g: int) -> np.ndarray:
    f = a[:, ::-1] if g >= 4 else a
    return np.ascontiguousarray(np.rot90(f, g % 4))


def geometric(a: np.ndarray, rng: np.random.Generator, p: dict) -> tuple[np.ndarray, dict]:
    """Rotation, zoom and translation about the centre, then (with probability crop_prob) a crop resized back."""
    from PIL import Image
    n = a.shape[0]
    ang = float(rng.uniform(-p["rotation_deg"], p["rotation_deg"]))
    sc = float(rng.uniform(*p["scale"]))
    tx, ty = (rng.uniform(-p["translation"], p["translation"], 2) * n).tolist()
    # PIL affine maps output -> input coordinates
    c, s = math.cos(math.radians(ang)) / sc, math.sin(math.radians(ang)) / sc
    cx = cy = n / 2
    m = (c, -s, cx - c * cx + s * cy - tx, s, c, cy - s * cx - c * cy - ty)
    x = np.asarray(Image.fromarray(a).transform((n, n), Image.AFFINE, m, resample=Image.BILINEAR, fillcolor=0))
    crop = 1.0
    if rng.random() < p["crop_prob"]:
        crop = float(rng.uniform(p["crop_min"], 1.0))
        w = int(round(crop * n))
        r0, c0 = rng.integers(0, n - w + 1, 2)
        x = _resize(x[r0:r0 + w, c0:c0 + w], n, Image.BILINEAR)
    return x, {"rotation": ang, "scale": sc, "tx": tx, "ty": ty, "crop": crop}


def photometric(a: np.ndarray, rng: np.random.Generator, p: dict) -> tuple[np.ndarray, str]:
    from skimage import exposure
    kind = ["gamma", "histeq", "clahe"][rng.integers(3)]
    x = a.astype(np.float64) / 255.0
    if kind == "gamma":
        y = x ** rng.uniform(*p["gamma"])
    elif kind == "histeq":
        y = exposure.equalize_hist(a, nbins=256)
    else:
        y = exposure.equalize_adapthist(a, clip_limit=0.01)
    return np.clip(np.round(y * 255), 0, 255).astype(np.uint8), kind


def make_copy(a: np.ndarray, level: str, rng: np.random.Generator, prm: dict) -> tuple[np.ndarray, dict]:
    """A synthetic copy of a (128 x 128 uint8) from the transformation family of `level`.

    Families are nested: L1 = preprocessing; L2 = L1 and a non-identity element of D4; L3 = L1, any element of D4
    and a geometric change; L4 = L3 and a photometric change."""
    info = {"level": level}
    if level == "L0":
        return a.copy(), info
    x = perturb_l1(a, rng, prm["L1_ranges"])
    if level == "L1":
        return x, info
    g = int(rng.integers(1, 8)) if level == "L2" else int(rng.integers(0, 8))
    x = apply_d4(x, g)
    info["d4"] = g
    if level == "L2":
        return x, info
    x, gi = geometric(x, rng, prm["L3_ranges"])
    info.update(gi)
    if level == "L3":
        return x, info
    x, kind = photometric(x, rng, prm["L4_ranges"])
    info["photometric"] = kind
    return x, info
