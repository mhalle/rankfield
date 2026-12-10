"""HU-band logits for CT: a rankfield-shaped field from intensities instead of a model.

Every function returns (K, Z, Y, X) float32 logits whose argmax is a tissue class and whose
margin has a physical reading:

* ``hu_logits``     margin = HU distance to the nearest band boundary, in units of the scan's
                    noise sigma (k = 1.7 / sigma makes softmax ~ the Gaussian flip probability).
* ``edge_temper``   same argmax, margin shrunk where the HU gradient says partial volume.
* ``mrf``           a few mean-field passes: neighbors vote, speckle flips.
* ``sdf_logits``    per-class signed distance in mm (positive inside), full precision.
* ``hybrid``        HU term + SDF term, everything float until rankfield.encode.

Nothing here is quantized; rankfield.encode is the only lossy step.
"""
from __future__ import annotations
import numpy as np
from scipy import ndimage as ndi

INF = 1e9
# name, lo, hi (HU). Contiguous except contrast/cancellous, which overlap on purpose:
# HU alone cannot tell iodine from trabecular bone, and the field should say so (a tie).
BANDS = [
    ("air",       -INF, -950),
    ("lung",      -950, -190),
    ("fat",       -190,  -30),
    ("fluid",      -30,   20),
    ("soft",        20,  100),
    ("contrast",   100,  350),
    ("cancellous", 150,  700),
    ("cortical",   700,  INF),
]
NAMES = [b[0] for b in BANDS]


def noise_sigma(hu: np.ndarray, lo=0, hi=100, win=5) -> float:
    """Noise sigma (HU) as the median local standard deviation (win x win, in-plane) over
    voxels whose local mean is soft tissue. Texture inflates it a little; it is the same
    estimator before and after smoothing, so the two are comparable (a median-residual MAD
    is not: smoothing correlates the noise and that estimator then reads far too low)."""
    sl = hu[:: max(1, hu.shape[0] // 24)].astype(np.float32)
    m1 = ndi.uniform_filter(sl, size=(1, win, win))
    m2 = ndi.uniform_filter(sl * sl, size=(1, win, win))
    sd = np.sqrt(np.maximum(m2 - m1 * m1, 0))
    sel = (m1 > lo) & (m1 < hi)
    return float(np.median(sd[sel]))


def band_distance(hu: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """HU distance outside [lo, hi]; 0 inside."""
    return np.maximum(np.maximum(lo - hu, hu - hi), 0.0)


def hu_logits(hu: np.ndarray, sigma: float, bands=BANDS) -> np.ndarray:
    k = np.float32(1.7 / sigma)
    h = hu.astype(np.float32)
    return np.stack([-k * band_distance(h, lo, hi) for _, lo, hi in bands])


def edge_sigma(hu: np.ndarray, sigma: float, spacing, alpha: float = 0.5) -> np.ndarray:
    """Per-voxel effective sigma: noise plus the HU change across alpha voxels of the local
    gradient (partial volume). Dividing logits by sigma_eff/sigma keeps the argmax."""
    g = ndi.gaussian_gradient_magnitude(hu.astype(np.float32), sigma=1.0)  # HU per voxel (index units)
    return np.sqrt(sigma ** 2 + (alpha * g) ** 2).astype(np.float32)


def edge_temper(logits: np.ndarray, hu: np.ndarray, sigma: float, spacing, alpha=0.5) -> np.ndarray:
    s = edge_sigma(hu, sigma, spacing, alpha)
    logits *= (sigma / s)[None]
    return logits


def mrf(logits: np.ndarray, beta: float = 1.5, iters: int = 2) -> np.ndarray:
    """Mean-field Potts smoothing: l' = l + beta * mean_26(q), q = softmax(l')."""
    import torch
    l0 = torch.from_numpy(logits)
    l = l0.clone()
    for _ in range(iters):
        q = torch.softmax(l, 0)
        avg = torch.nn.functional.avg_pool3d(q[None], 3, stride=1, padding=1, count_include_pad=False)[0]
        l = l0 + beta * avg
    return l.numpy()


def sdf(mask: np.ndarray, spacing) -> np.ndarray:
    """Signed distance in mm, positive inside, full float, unclamped. Zero-level halfway
    between the last inside and first outside voxel centers."""
    if not mask.any():
        return None
    if mask.all():
        return np.full(mask.shape, INF, np.float32)
    din = ndi.distance_transform_edt(mask, sampling=spacing)
    dout = ndi.distance_transform_edt(~mask, sampling=spacing)
    # EDT is center-to-center; the surface sits half a step between them
    h = 0.5 * float(min(spacing))
    return np.where(mask, din - h, h - dout).astype(np.float32)


def sdf_stack(labels: np.ndarray, K: int, spacing) -> np.ndarray:
    """(K, Z, Y, X) SDFs (mm). A class absent from the scan gets -(largest extent)."""
    far = -float(np.linalg.norm(np.array(labels.shape) * np.array(spacing)))
    out = np.empty((K, *labels.shape), np.float32)
    for c in range(K):
        d = sdf(labels == c, spacing)
        out[c] = far if d is None else d
    return out


def smooth_sdf(S: np.ndarray, spacing, mm: float) -> np.ndarray:
    """Gaussian-smooth each SDF (full precision). Removes islands thinner than ~mm."""
    sig = [mm / s for s in spacing]
    return np.stack([ndi.gaussian_filter(s, sig) for s in S])


def exact_margin(logits: np.ndarray):
    """(winner, lead over runner-up) from full-precision logits."""
    part = np.partition(logits, -2, axis=0)
    top, second = part[-1], part[-2]
    return logits.argmax(0), top - second


def body_mask(hu: np.ndarray) -> np.ndarray:
    m = hu > -500
    m = ndi.binary_opening(m, iterations=2)
    lab, n = ndi.label(m)
    if n == 0:
        return m
    sizes = ndi.sum(m, lab, range(1, n + 1))
    m = lab == (1 + int(np.argmax(sizes)))
    return np.stack([ndi.binary_fill_holes(s) for s in m])


# ---- hierarchy: coarse groups first, leaves within -------------------------------------
GROUPS = {"gas": ["air", "lung"], "nonbone": ["fat", "fluid", "soft", "contrast"],
          "bone": ["cancellous", "cortical"]}
GROUP_BANDS = [("gas", -INF, -190), ("nonbone", -190, 350), ("bone", 150, INF)]


def _logsoftmax(L, axis=0):
    m = L.max(axis, keepdims=True)
    return L - m - np.log(np.exp(L - m).sum(axis, keepdims=True))


def hier_logits(hu: np.ndarray, sigma: float):
    """log p(leaf) = log p(group) + log p(leaf | group), each level its own band softmax.
    Returns (leaf logits (K,...), level-1 logits (3,...), level-2 within-group logits (K,...))."""
    L1 = hu_logits(hu, sigma, GROUP_BANDS)
    L2 = hu_logits(hu, sigma, BANDS)
    lp1 = _logsoftmax(L1)
    out = np.empty_like(L2)
    lp2 = np.empty_like(L2)
    for g, (gname, members) in enumerate(GROUPS.items()):
        idx = [NAMES.index(n) for n in members]
        lp2[idx] = _logsoftmax(L2[idx])
        out[idx] = lp1[g][None] + lp2[idx]
    return out, L1, lp2


def group_index():
    return [[NAMES.index(n) for n in m] for m in GROUPS.values()]
