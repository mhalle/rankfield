"""Where do bone-surface crossings land between voxel centres, for float vs clipped vs stored logits?"""
import json, sys
from pathlib import Path
import numpy as np, torch
import rankfield as rf
sys.path.insert(0, "/home/user/rankfield/experiments/hu_field")
import hufield as H
vols = Path("/home/user/hu_exp/vols"); name = "lidc_idri_LIDC-IDRI-0128"
meta = {m["name"]: m for m in json.load(open(vols / "meta.json"))}[name]
hu = np.maximum(np.load(vols / f"{name}.npy").astype(np.float32), -1024)
sp = tuple(float(v) for v in meta["spacing"])
body = H.body_mask(hu)
z0 = hu.shape[0] // 2; sl = slice(z0 - 20, z0 + 20)
hu, body = np.ascontiguousarray(hu[sl]), body[sl]
o = H.v2_fields(hu, body, sp, with_hybrid=False)
L = o["mrf"]
c = H.NAMES.index("cortical")
phi = H.class_phi(L, c).astype(np.float32)
def tfrac(f, axis):
    a = np.moveaxis(f, axis, 0); x0, x1 = a[:-1], a[1:]
    m = (np.sign(x0) != np.sign(x1)) & (x0 != x1)
    return (x0[m] / (x0[m] - x1[m]))
res = {}
code8 = rf.encode(torch.from_numpy(L), depth=6)                    # store default clip 8
dec8 = rf.margin(code8, c)
for clip in (64.0,):
    codeB = rf.encode(torch.from_numpy(L), depth=6, clip=clip, gap_range=max(64.0, clip))
    decB = rf.margin(codeB, c)
slope = []
for nm, f in [("float", phi), ("float clipped ±8", np.clip(phi, -8, 8)), ("store clip 8 (decoded)", dec8),
              ("store clip 64 (decoded)", decB)]:
    t = np.concatenate([tfrac(f, ax) for ax in (1, 2, 0)])
    res[nm] = dict(n=int(t.size), mid=float(np.mean(np.abs(t - 0.5) < 0.02)), std=float(t.std()))
    print(f"{nm:26s} crossings {t.size:7d}  at mid-cell (|t-.5|<.02): {100*res[nm]['mid']:5.1f}%  std(t) {t.std():.3f}")
g = np.abs(np.diff(phi, axis=2)); edge = (np.sign(phi[:, :, :-1]) != np.sign(phi[:, :, 1:]))
print("median |phi step| across an x-crossing (logits):", float(np.median(g[edge])))
print("phi range near surface p5/p95:", np.percentile(phi[np.abs(phi) < 50], [5, 95]))
np.save("/home/user/hu_exp/clip/L_slab.npy", L); json.dump(res, open("/home/user/hu_exp/clip/res.json", "w"), indent=1)
