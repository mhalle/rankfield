"""One scan through every variant: logits -> rankfield.encode -> store -> measurements.
usage: python run.py VOLS_DIR NAME OUT_DIR"""
import json, sys, time, shutil
from pathlib import Path
import numpy as np, torch
from scipy import ndimage as ndi
import numcodecs
import rankfield as rf
sys.path.insert(0, str(Path(__file__).parent))
import hufield as H

vols, name, outd = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
outd.mkdir(parents=True, exist_ok=True)
meta = {m["name"]: m for m in json.load(open(vols / "meta.json"))}[name]
hu = np.load(vols / f"{name}.npy").astype(np.float32)
hu = np.maximum(hu, -1024)              # padding values (-2048/-3024) are outside-FOV markers
sp = tuple(float(v) for v in meta["spacing"])
K = len(H.BANDS)
res = dict(name=name, meta=meta, variants={})
body = H.body_mask(hu)
# crop to the body's bounding box (+4 voxels) and cap the voxel count with a central z slab,
# so the K-channel float logits (and the SDF stack beside them) fit in memory
nz = [np.flatnonzero(body.any(axis=tuple(j for j in range(3) if j != a))) for a in range(3)]
box = [(max(0, int(v[0]) - 4), min(n, int(v[-1]) + 5)) for v, n in zip(nz, hu.shape)]
cap = 24_000_000
plane = (box[1][1] - box[1][0]) * (box[2][1] - box[2][0])
zn = box[0][1] - box[0][0]
if zn * plane > cap:
    keep = cap // plane; c = (box[0][0] + box[0][1]) // 2
    box[0] = (max(0, c - keep // 2), max(0, c - keep // 2) + keep)
hu = np.ascontiguousarray(hu[box[0][0]:box[0][1], box[1][0]:box[1][1], box[2][0]:box[2][1]])
body = body[box[0][0]:box[0][1], box[1][0]:box[1][1], box[2][0]:box[2][1]]
res["crop"] = box
res["cropped_shape"] = list(hu.shape)
res["body_frac"] = float(body.mean())
zmid = int(np.argmax(body.sum((1, 2)) * (np.arange(len(body)) > len(body) * 0.3) * (np.arange(len(body)) < len(body) * 0.7)))
res["zslice"] = zmid
sl = {"hu": hu[zmid].astype(np.int16), "body": body[zmid]}
zst = numcodecs.Zstd(level=9)
res["baseline"] = dict(
    hu_int16_raw=hu.size * 2,
    hu_int16_zstd=len(zst.encode(np.ascontiguousarray(hu.astype(np.int16)))),
    dense_fp16_logits=hu.size * K * 2,
)
t0 = time.time()
sig_raw = H.noise_sigma(hu)
hs = ndi.gaussian_filter(hu, (0.0, 0.7, 0.7))          # light in-plane denoise
sig_s = H.noise_sigma(hs)
res["sigma_raw"], res["sigma_smooth"] = sig_raw, sig_s
g = ndi.gaussian_gradient_magnitude(hs, 1.0)            # HU per voxel step


def measure(key, L, extra_slices=True, depth=6):
    t = time.time()
    win, lead = H.exact_margin(L)
    code = rf.encode(torch.from_numpy(L), depth=depth)
    enc_s = time.time() - t
    lut = rf.levels(code.meta)
    r0 = code.ranks[0].astype(np.int64) - 1
    s0 = code.support[0]
    dec_lead = np.where(s0 == 0, np.float32(np.inf), lut[s0])
    clip = code.clip
    agree = float((r0 == win).mean())
    a, b = np.minimum(lead, clip), np.minimum(dec_lead, clip)
    near = lead < clip
    err = np.abs(a - b)[near]
    # store on disk
    code.labels = list(range(1, K + 1))
    code.geometry = rf.Geometry.aligned(L.shape[1:], sp)
    p = outd / f"{name}.{key}.duckn"
    if p.exists(): shutil.rmtree(p)
    rf.store.write_parts(p, [rf.Part(code, name=key)], centering="cell")
    disk = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    shutil.rmtree(p)
    lab_bytes = len(zst.encode(np.ascontiguousarray(win.astype(np.uint8))))
    used = (code.ranks > 0).sum(0)
    bm = body
    amb = (lead < 1.0) & bm
    # which pairs are ambiguous
    part = np.argsort(L, axis=0)[-2] if False else None
    second = code.ranks[1].astype(np.int64) - 1
    pairs = {}
    w_amb, s_amb = win[amb], second[amb]
    for i in range(K):
        for j in range(K):
            n = int(((w_amb == i) & (s_amb == j)).sum())
            if n: pairs[f"{H.NAMES[i]}|{H.NAMES[j]}"] = n
    frac = {H.NAMES[c]: float(((win == c) & bm).sum() / bm.sum()) for c in range(K)}
    meanhu = {H.NAMES[c]: (float(hu[(win == c) & bm].mean()) if ((win == c) & bm).any() else None) for c in range(K)}
    v = dict(encode_s=enc_s, raw_bytes=int(code.nbytes), store_bytes=int(disk), label_zstd=lab_bytes,
             label_agree=agree, ties=float((lead == 0).mean()),
             lead_err_mean=float(err.mean()) if err.size else 0.0, lead_err_p99=float(np.percentile(err, 99)) if err.size else 0.0,
             lead_err_max=float(err.max()) if err.size else 0.0,
             depth_hist=np.bincount(used.ravel(), minlength=depth + 1).tolist(),
             amb_body=float(amb.sum() / bm.sum()), amb_pairs=dict(sorted(pairs.items(), key=lambda x: -x[1])[:10]),
             class_frac=frac, class_meanhu=meanhu, max_tail=code.meta.get("max_tail"))
    res["variants"][key] = v
    if extra_slices:
        sl[f"{key}_win"] = win[zmid].astype(np.int8)
        sl[f"{key}_lead"] = lead[zmid].astype(np.float32)
        sl[f"{key}_declead"] = np.minimum(dec_lead[zmid], 64).astype(np.float32)
        sl[f"{key}_second"] = second[zmid].astype(np.int8)
    print(key, json.dumps({k: v[k] for k in ("raw_bytes", "store_bytes", "label_agree", "amb_body", "lead_err_p99", "encode_s")}), flush=True)
    return code, win, lead


# A: raw HU bands, noise-scaled
L = H.hu_logits(hu, sig_raw); measure("hu_raw", L); del L
L = H.hu_logits(hu, sig_raw); measure("hu_raw_d3", L, extra_slices=False, depth=3); del L
# B: denoised HU
L = H.hu_logits(hs, sig_s); _, win_b, lead_b = measure("hu_smooth", L)
# C: + edge temper (same argmax, softer at edges)
L = H.edge_temper(L, hs, sig_s, sp, alpha=0.5); _, win_c, lead_c = measure("hu_edge", L)
# D: + mean-field MRF
L = H.mrf(L, beta=2.0, iters=3); _, win_d, lead_d = measure("hu_mrf", L)
Lhu = L                                                  # keep D's logits (full float) for the hybrid
res["mrf_changed"] = float((win_d != win_b).mean())
del L
# E: pure SDF of D's labels, full float; logit = sdf/2 so the lead reads ~ mm to the nearest surface
S = H.sdf_stack(win_d, K, sp)
codeE, win_e, lead_e = measure("sdf", S / 2.0)
# HU-implied distance vs true distance at the boundary band: d_hu = lead_hu_in_HU / |grad| (mm)
near = (np.abs(np.take_along_axis(S, win_d[None].astype(np.int64), 0)[0]) < 4.0) & body
idx = np.flatnonzero(near)
rng = np.random.default_rng(0); idx = rng.choice(idx, min(200000, idx.size), replace=False)
lead_hu_HU = (lead_c.ravel()[idx] * sig_s / 1.7)  # back to HU (edge-tempered leads would bias; use B's)
lead_hu_HU = lead_b.ravel()[idx] * sig_s / 1.7
gmm = g.ravel()[idx] / min(sp)                         # HU per mm (in-plane step approx)
true_d = np.take_along_axis(S, win_d[None].astype(np.int64), 0)[0].ravel()[idx]
np.savez_compressed(outd / f"{name}.dist_pairs.npz", d_hu=lead_hu_HU / np.maximum(gmm, 1e-3), true_d=true_d, grad=gmm)
# SDF quantization: every stored class's decoded deficit vs exact, as a function of |deficit|
Ld = S / 2.0
top = Ld.max(0)
qs = []
for c in range(K):
    ex = Ld[c] - top
    de = rf.deficit(codeE, c)
    stored = np.zeros(ex.shape, bool)
    for j in range(codeE.ranks.shape[0]):
        stored |= codeE.ranks[j] == c + 1
    e = ex[stored].ravel(); d = de[stored].ravel()
    pick = rng.choice(e.size, min(40000, e.size), replace=False) if e.size else []
    qs.append(np.stack([e[pick], d[pick]]))
np.save(outd / f"{name}.sdf_quant.npy", np.concatenate(qs, 1))
del Ld
# SDF groups: rankfield's group margin (d_S - d_notS) from the flat SDF store vs the union's true SDF
gi = H.group_index()
gm = rf.decode_groups(codeE, gi).numpy()
gchk = {}
for g, members in enumerate(gi):
    um = np.isin(win_d, members)
    if um.all() or not um.any():
        continue
    true = H.sdf(um, sp)
    near_s = np.abs(true) < 6
    gchk[list(H.GROUPS)[g]] = dict(sign_agree=float(((gm[g] > 0) == um).mean()),
                                   ratio_med=float(np.median(gm[g][near_s & um] / np.maximum(true[near_s & um], 1e-3))),
                                   corr=float(np.corrcoef(gm[g][near_s], true[near_s])[0, 1]))
    if g == 1:
        sl["group_sdf_dec"] = gm[g][zmid]; sl["group_sdf_true"] = true[zmid]
res["sdf_group_check"] = gchk
print("sdf groups", gchk, flush=True)
del gm
# F: hybrid, everything full float: HU term (D) + smoothed SDF of D's labels
Ss = H.smooth_sdf(S, sp, mm=1.5)
del S
L = Lhu + Ss / 2.0
codeF, win_f, lead_f = measure("hybrid", L)
res["hybrid_changed_vs_mrf"] = float((win_f != win_d).mean())
del L, Ss, Lhu
# G: hierarchy on the denoised HU. Leaves = level-1 log-prob + level-2 log-prob within group.
Lh, L1, lp2 = H.hier_logits(hs, sig_s)
codeH, win_h, lead_h = measure("hier", Lh)
w1, m1 = H.exact_margin(L1)
grp_of = np.zeros(K, int)
for g, mem in enumerate(gi):
    grp_of[mem] = g
# level-2 margin within the winner's own group
m2 = np.full(hs.shape, np.inf, np.float32)
for g, mem in enumerate(gi):
    if len(mem) < 2: continue
    sub = lp2[mem]; part = np.sort(sub, 0)
    sel = w1 == g
    m2[sel] = (part[-1] - part[-2])[sel]
path_min = np.minimum(m1, m2)
nb = body
res["hier"] = dict(
    agree_flat=float((win_h == win_b).mean()),
    lead_vs_pathmin_corr=float(np.corrcoef(lead_h[nb].ravel()[::50], np.minimum(path_min, 50)[nb].ravel()[::50])[0, 1]),
    lead_le_pathmin=float((lead_h[nb] <= path_min[nb] + 1e-3).mean()),
    amb_level1=float(((m1 < 1) & nb).sum() / nb.sum()),
    amb_level2=float(((m2 < 1) & nb).sum() / nb.sum()),
    amb_pathmin=float(((path_min < 1) & nb).sum() / nb.sum()))
# level 1 stored on its own (K=3) vs read back from the flat leaves with decode_groups
code1 = rf.encode(torch.from_numpy(np.ascontiguousarray(L1)), depth=3)
code1.labels = [1, 2, 3]; code1.geometry = rf.Geometry.aligned(hs.shape, sp)
p1 = outd / f"{name}.level1.duckn"
if p1.exists(): shutil.rmtree(p1)
rf.store.write_parts(p1, [rf.Part(code1, name="level1")], centering="cell")
res["hier"]["level1_store_bytes"] = int(sum(f.stat().st_size for f in p1.rglob("*") if f.is_file())); shutil.rmtree(p1)
gflat = rf.decode_groups(codeH, gi).numpy()
own = np.take_along_axis(gflat, w1[None].astype(np.int64), 0)[0]
res["hier"]["groups_from_leaves_vs_level1"] = dict(
    sign_agree=float((gflat.argmax(0) == w1).mean()),
    lead_absdiff_p50=float(np.median(np.abs(np.minimum(own, 8) - np.minimum(m1, 8)))),
    lead_absdiff_p99=float(np.percentile(np.abs(np.minimum(own, 8) - np.minimum(m1, 8)), 99)))
sl["hier_m1"] = m1[zmid]; sl["hier_m2"] = np.minimum(m2[zmid], 64); sl["hier_lead"] = lead_h[zmid]
print("hier", res["hier"], flush=True)
del Lh, L1, lp2, gflat
# restore the hybrid onto a 2x grid in a small ROI around the slice, linear vs nearest
codeF.labels = list(range(1, K + 1)); codeF.geometry = rf.Geometry.aligned(hu.shape, sp)
try:
    fine = tuple(s / 2 for s in sp)
    G2 = rf.Grid(shape=tuple(2 * n for n in hu.shape), spacing=fine, origin=tuple(-s / 4 for s in sp))
    Z2 = 2 * zmid
    roi = ((Z2, Z2 + 1), (0, 2 * hu.shape[1]), (0, 2 * hu.shape[2]))
    out_lin = rf.restore([rf.Part(codeF)], grid=G2, interp="linear", roi=roi)
    out_nn = rf.restore([rf.Part(codeF)], grid=G2, interp="nearest", roi=roi)
    sl["restore_lin"] = np.asarray(out_lin.labels)[0].astype(np.int8)
    sl["restore_nn"] = np.asarray(out_nn.labels)[0].astype(np.int8)
except Exception as e:
    res["restore_error"] = repr(e)
    print("restore failed", repr(e))
np.savez_compressed(outd / f"{name}.slices.npz", **sl)
res["total_s"] = time.time() - t0
json.dump(res, open(outd / f"{name}.json", "w"), indent=1)
print("done", name, round(res["total_s"]), "s")
