"""Round 2 on one scan: v1 hybrid (labels, for the before) vs v2 mrf / hybrid, encoded.
usage: python run2.py VOLS NAME OUT"""
import json, sys, time, shutil
from pathlib import Path
import numpy as np, torch
from scipy import ndimage as ndi
import numcodecs
import rankfield as rf
sys.path.insert(0, str(Path(__file__).parent))
import hufield as H

vols, name, outd = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]); outd.mkdir(parents=True, exist_ok=True)
meta = {m["name"]: m for m in json.load(open(vols / "meta.json"))}[name]
hu = np.maximum(np.load(vols / f"{name}.npy").astype(np.float32), -1024)
sp = tuple(float(v) for v in meta["spacing"]); K = 8
body = H.body_mask(hu)
nz = [np.flatnonzero(body.any(axis=tuple(j for j in range(3) if j != a))) for a in range(3)]
box = [(max(0, int(v[0]) - 4), min(n, int(v[-1]) + 5)) for v, n in zip(nz, hu.shape)]
cap = 24_000_000; plane = (box[1][1] - box[1][0]) * (box[2][1] - box[2][0])
if (box[0][1] - box[0][0]) * plane > cap:
    keep = cap // plane; c = (box[0][0] + box[0][1]) // 2; box[0] = (max(0, c - keep // 2), max(0, c - keep // 2) + keep)
s_ = tuple(slice(a, b) for a, b in box)
hu = np.ascontiguousarray(hu[s_]); body = body[s_]
t0 = time.time()
zst = numcodecs.Zstd(level=9)
res = dict(name=name, meta=meta, variants={}, crop=box)
zmid = json.load(open(Path(sys.argv[3]).parent / "out" / f"{name}.json"))["zslice"]
sl = {"hu": hu[zmid].astype(np.int16), "body": body[zmid]}

# v1 hybrid labels (the before)
hs = ndi.gaussian_filter(hu, (0.0, 0.7, 0.7)); sig = H.noise_sigma(hs)
L = H.hu_logits(hs, sig); L = H.edge_temper(L, hs, sig, sp); L = H.mrf(L, 2.0, 3)
S = H.sdf_stack(L.argmax(0), K, sp); L = L + H.smooth_sdf(S, sp, 1.5) / 2.0; del S
w1 = L.argmax(0).astype(np.int8); del L
sl["v1_win"] = w1[zmid]

o = H.v2_fields(hu, body, sp)
res.update(sigma=o["sigma"], peaks=o["peaks"], calib=o["calib"], bands=[[n, lo, hi] for n, lo, hi in o["bands"]])
sl["pv_weight"] = o["pv_weight"][zmid]


def measure(key, L):
    part = np.partition(L, -2, axis=0); lead = part[-1] - part[-2]; win = L.argmax(0)
    code = rf.encode(torch.from_numpy(np.ascontiguousarray(L)), depth=6)
    lut = rf.levels(code.meta); s0 = code.support[0]
    dec = np.where(s0 == 0, np.inf, lut[s0]); near = lead < code.clip
    err = np.abs(np.minimum(lead, 8) - np.minimum(dec, 8))[near]
    code.labels = list(range(1, K + 1)); code.geometry = rf.Geometry.aligned(L.shape[1:], sp)
    p = outd / f"{name}.{key}.duckn"
    if p.exists(): shutil.rmtree(p)
    rf.store.write_parts(p, [rf.Part(code, name=key)], centering="cell")
    disk = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()); shutil.rmtree(p)
    bm = body
    v = dict(store_bytes=int(disk), label_agree=float((code.ranks[0].astype(int) - 1 == win).mean()),
             lead_err_p99=float(np.percentile(err, 99)) if err.size else 0.0,
             amb_body=float(((lead < 1) & bm).sum() / bm.sum()),
             class_frac={H.NAMES[c]: float(((win == c) & bm).sum() / bm.sum()) for c in range(K)},
             class_meanhu={H.NAMES[c]: (float(hu[(win == c) & bm].mean()) if ((win == c) & bm).any() else None) for c in range(K)},
             thin={H.NAMES[c]: H.thin_fraction(win, c) for c in range(K)})
    res["variants"][key] = v
    sl[f"{key}_win"] = win[zmid].astype(np.int8); sl[f"{key}_lead"] = lead[zmid].astype(np.float32)
    print(key, json.dumps({k: v[k] for k in ("store_bytes", "label_agree", "amb_body", "lead_err_p99")}), flush=True)
    return win


w2m = measure("v2_mrf", o["mrf"])
w2 = measure("v2_hybrid", o["hybrid"])
bm = body
res["v1_hybrid"] = dict(class_frac={H.NAMES[c]: float(((w1 == c) & bm).sum() / bm.sum()) for c in range(K)},
                        class_meanhu={H.NAMES[c]: (float(hu[(w1 == c) & bm].mean()) if ((w1 == c) & bm).any() else None) for c in range(K)},
                        thin={H.NAMES[c]: H.thin_fraction(w1, c) for c in range(K)})
res["changed_v1_v2"] = float((w1 != w2).mean())
res["outside_nonair_v1"] = float(((w1 != 0) & ~bm).mean()); res["outside_nonair_v2"] = float(((w2 != 0) & ~bm).mean())
np.savez_compressed(outd / f"{name}.slices.npz", **sl)
res["total_s"] = time.time() - t0
json.dump(res, open(outd / f"{name}.json", "w"), indent=1)
print("done", name, round(res["total_s"]), "s", flush=True)
