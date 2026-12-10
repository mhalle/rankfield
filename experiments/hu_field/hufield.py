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


def class_phi(L: np.ndarray, c: int) -> np.ndarray:
    """Continuous level-set function of class c: its logit minus the best rival's.
    Positive inside c, zero on the decision surface, and (near a two-band edge) linear in
    HU, so its zero crossing is the HU isosurface at the band edge, not a voxel face."""
    rest = np.delete(L, c, axis=0).max(0)
    return (L[c] - rest).astype(np.float64)


def subvoxel_sdf(phi: np.ndarray, spacing, narrow: float | None = None) -> np.ndarray:
    """Signed distance (mm, positive inside) to the zero level set of a continuous phi,
    with the surface placed by linear interpolation of phi between voxel centres (fast
    marching), instead of at the half-voxel face of a binary mask."""
    import skfmm
    if phi.min() > 0:
        return np.full(phi.shape, INF, np.float32)
    if phi.max() <= 0:
        return None
    dx = tuple(float(s) for s in spacing)
    d = skfmm.distance(phi, dx=dx, narrow=narrow) if narrow else skfmm.distance(phi, dx=dx)
    if np.ma.isMaskedArray(d):
        far = (narrow or 0) + max(dx)
        d = np.where(d.mask, np.sign(phi) * far, d.data)
    return d.astype(np.float32)


def subvoxel_sdf_stack(L: np.ndarray, spacing, narrow: float | None = None) -> np.ndarray:
    """(K, Z, Y, X) sub-voxel SDFs from the logits themselves (no argmax, no binary EDT)."""
    K = L.shape[0]
    far = -float(np.linalg.norm(np.array(L.shape[1:]) * np.array(spacing)))
    out = np.empty(L.shape, np.float32)
    import time
    for c in range(K):
        t0 = time.time()
        d = subvoxel_sdf(class_phi(L, c), spacing, narrow)
        print(f"  subvoxel sdf class {c}: {time.time() - t0:.1f} s", flush=True)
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


# ---- round 2: per-scan calibration, partial-volume endpoints, class-weighted prior -------
REF_PEAKS = {"fat": -100.0, "soft": 40.0}


def fit_peaks(hu: np.ndarray, body: np.ndarray, step: int = 2) -> dict:
    """Peaks of the body histogram, from a strongly smoothed copy (the BONE kernel's noise
    widens every peak, so peaks are found where the noise is averaged away). Returns HU of
    air, lung, fat and soft peaks; None for a peak with too little mass to trust."""
    sm = ndi.gaussian_filter(hu[::step].astype(np.float32), (0.5, 1.5, 1.5))
    b = body[::step]
    edges = np.arange(-1100, 400, 5.0)
    c = edges[:-1] + 2.5
    hb, _ = np.histogram(sm[b], edges)
    ho, _ = np.histogram(sm[~b], edges)
    hb = ndi.gaussian_filter1d(hb.astype(float), 2); ho = ndi.gaussian_filter1d(ho.astype(float), 2)
    n = hb.sum()
    out = {}
    for name, lo, hi, h, minfrac in [("air", -1060, -955, ho, 0.0), ("lung", -950, -500, hb, 0.02),
                                    ("fat", -180, -40, hb, 0.02), ("soft", 10, 100, hb, 0.02)]:
        sel = (c > lo) & (c < hi)
        if h[sel].sum() <= minfrac * (n if h is hb else h.sum()) or h[sel].max() == 0:
            out[name] = None; continue
        i = np.argmax(h[sel]); cc = c[sel]; hh = h[sel]
        if i == 0 or i == len(hh) - 1:      # a slope into the window, not a peak inside it
            out[name] = None; continue
        # sub-bin: parabola through the peak and its neighbours
        if 0 < i < len(hh) - 1:
            d = hh[i - 1] - 2 * hh[i] + hh[i + 1]
            off = 0.5 * (hh[i - 1] - hh[i + 1]) / d if d != 0 else 0
        else:
            off = 0
        out[name] = float(cc[i] + off * 5)
    return out


def calibrated_bands(peaks: dict):
    """Bands moved to this scan. Soft tissue and denser: an affine map fixed by the fat and
    soft-tissue peaks (scale clamped to 0.85..1.15) carries the reference edges onto this
    scan's HU. Air/lung: the edge sits at the midpoint between the air and lung peaks when
    both are found, else -950. Returns (bands, info)."""
    f, s = peaks.get("fat"), peaks.get("soft")
    if f is not None and s is not None and s - f > 60:
        a = float(np.clip((s - f) / (REF_PEAKS["soft"] - REF_PEAKS["fat"]), 0.85, 1.15))
        b = s - a * REF_PEAKS["soft"]
    elif f is not None:
        a, b = 1.0, float(np.clip(f - REF_PEAKS["fat"], -30, 30))   # fat alone: shift only
    else:
        a, b = 1.0, 0.0
    m = lambda v: v if abs(v) >= INF else a * v + b
    air_lung = -950.0
    if peaks.get("air") is not None and peaks.get("lung") is not None:
        air_lung = float(np.clip(0.5 * (peaks["air"] + peaks["lung"]), -990, -880))
    bands = []
    for name, lo, hi in BANDS:
        lo2, hi2 = m(lo), m(hi)
        if name == "air": hi2 = air_lung
        if name == "lung": lo2 = air_lung
        bands.append((name, lo2, hi2))
    return bands, dict(scale=a, offset=b, air_lung=air_lung)


def band_of(h, bands):
    """Index of the band whose interval is nearest to each HU (ties -> first)."""
    d = np.stack([band_distance(h, lo, hi) for _, lo, hi in bands])
    return d.argmin(0)


def pv_endpoints(hs: np.ndarray, sigma: float, bands, size=(3, 5, 5), k_lo=6.0, k_hi=10.0):
    """Partial-volume model. In a neighbourhood whose HU range is far beyond noise, a voxel
    between the local min and max is read as a blend of the two ends: its plausible classes
    are the bands of the ends, not whatever band its mixed value lands in. Returns the
    per-voxel end classes, the blend fraction f toward the max, and the edge weight w in
    [0, 1] (0 where the range is within noise)."""
    # the ends come from a further-smoothed copy: the min of 75 noisy voxels is a noise
    # excursion (lung read as air beside every vessel), not the far side of an edge
    hz = ndi.gaussian_filter(hs, (0.5, 1.0, 1.0))
    lo = ndi.minimum_filter(hz, size=size)
    hi = ndi.maximum_filter(hz, size=size)
    R = hi - lo
    w = np.clip((R - k_lo * sigma) / ((k_hi - k_lo) * sigma), 0, 1).astype(np.float32)
    f = np.clip((hs - lo) / np.maximum(R, 1e-3), 0, 1).astype(np.float32)
    return band_of(lo, bands), band_of(hi, bands), f, w


def pv_logits(L: np.ndarray, ends, strength: float = 6.0) -> np.ndarray:
    """Add the endpoint prior: every class that is neither end loses up to `strength`
    logits where the edge weight is 1; the nearer end (by blend fraction) gains a little."""
    cmin, cmax, f, w = ends
    K = L.shape[0]
    for c in range(K):
        p = np.where(cmin == c, 1 - f, 0) + np.where(cmax == c, f, 0)
        p = np.minimum(p + (cmin == c) * (cmax == c), 1)  # both ends the same class
        endpoint = (cmin == c) | (cmax == c)
        L[c] += w * strength * np.where(endpoint, 0.5 * (p - 0.5), -1.0).astype(np.float32)
    return L


def mrf_weighted(logits: np.ndarray, betas, iters: int = 5) -> np.ndarray:
    """Mean-field Potts with a per-class coupling: a class with a larger beta is pulled
    harder toward its neighbourhood (soft tissue, fat, fluid get the strong prior)."""
    import torch
    l0 = torch.from_numpy(logits)
    b = torch.tensor(betas, dtype=torch.float32)[:, None, None, None]
    l = l0.clone()
    for _ in range(iters):
        q = torch.softmax(l, 0)
        avg = torch.nn.functional.avg_pool3d(q[None], 3, stride=1, padding=1, count_include_pad=False)[0]
        l = l0 + b * avg
    return l.numpy()


SOFTISH = ("fat", "fluid", "soft")
BETAS_V2 = [4.0 if n in SOFTISH else 2.0 for n in NAMES]
SMOOTH_MM_V2 = [3.0 if n in SOFTISH else 1.5 for n in NAMES]


def smooth_sdf_per_class(S: np.ndarray, spacing, mm_per_class) -> np.ndarray:
    return np.stack([ndi.gaussian_filter(s, [mm / sp for sp in spacing]) for s, mm in zip(S, mm_per_class)])


def thin_fraction(labels: np.ndarray, c: int) -> float:
    """Share of class c's voxels that a one-voxel 3D opening removes: shells and rims."""
    m = labels == c
    n = m.sum()
    if n == 0:
        return 0.0
    return float((m & ~ndi.binary_opening(m)).sum() / n)


def v2_fields(hu: np.ndarray, body: np.ndarray, spacing, pv_strength=6.0, with_hybrid=True, subvoxel=False):
    """Round-2 pipeline, full float: calibrated bands -> noise-scaled logits -> edge temper
    -> partial-volume endpoint prior -> class-weighted MRF; then the hybrid adds per-class
    smoothed SDFs (3 mm for fat/fluid/soft, 1.5 mm otherwise)."""
    hs = ndi.gaussian_filter(hu, (0.0, 0.7, 0.7))
    sig = noise_sigma(hs)
    pk = fit_peaks(hu, body)
    bands, info = calibrated_bands(pk)
    L = hu_logits(hs, sig, bands)
    L = edge_temper(L, hs, sig, spacing)
    ends = pv_endpoints(hs, sig, bands)
    L = pv_logits(L, ends, pv_strength)
    # outside the body (largest connected component, holes filled) is air: removes the table,
    # the field-of-view ring and the lung-band rim on the skin's outer side
    L[NAMES.index("air")] += np.where(body, 0.0, 12.0).astype(np.float32)
    # lung parenchyma never touches the skin: lung-band voxels within 4 mm of the body's
    # outside are the skin's partial-volume rim (the shell that hid everything in round 1)
    skin = ndi.distance_transform_edt(body, sampling=spacing) < 4.0
    L[NAMES.index("lung")] -= np.where(skin, 10.0, 0.0).astype(np.float32)
    L = mrf_weighted(L, BETAS_V2, 5)
    out = dict(hs=hs, sigma=sig, peaks=pk, calib=info, bands=bands, mrf=L, pv_weight=ends[3])
    if with_hybrid:
        # narrow band of 16 mm: SDF/2 saturates the store's 8-logit clip there anyway
        S = subvoxel_sdf_stack(L, spacing, narrow=16.0) if subvoxel else sdf_stack(L.argmax(0), len(bands), spacing)
        if subvoxel:
            out["sdf_sub"] = S
        out["hybrid"] = L + smooth_sdf_per_class(S, spacing, SMOOTH_MM_V2) / 2.0
    return out
