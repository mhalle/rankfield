"""Write one scan's HU-band field as a ranked .duckn store that sdfview can render.
usage: python export_store.py VOLS NAME OUTDIR [variant]
variant: hybrid (default) | hu_mrf | hu_smooth
Adds a duckn `seg` extension (names, colors; air is the background role), a `distance`
array (|winner's own SDF| in mm, uint8, sdfview's convention) and writes the HU as a
duckn image array beside the store for the cut face."""
import json, sys, shutil
from pathlib import Path
import numpy as np, torch, zarr
from scipy import ndimage as ndi
import rankfield as rf
sys.path.insert(0, str(Path(__file__).parent))
import hufield as H

vols, name, outd = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
variant = sys.argv[4] if len(sys.argv) > 4 else "hybrid"
meta = {m["name"]: m for m in json.load(open(vols / "meta.json"))}[name]
hu = np.maximum(np.load(vols / f"{name}.npy").astype(np.float32), -1024)
sp = tuple(float(v) for v in meta["spacing"])
K = len(H.BANDS)
body = H.body_mask(hu)
nz = [np.flatnonzero(body.any(axis=tuple(j for j in range(3) if j != a))) for a in range(3)]
box = [(max(0, int(v[0]) - 4), min(n, int(v[-1]) + 5)) for v, n in zip(nz, hu.shape)]
cap = 24_000_000
plane = (box[1][1] - box[1][0]) * (box[2][1] - box[2][0])
if (box[0][1] - box[0][0]) * plane > cap:
    keep = cap // plane; c = (box[0][0] + box[0][1]) // 2
    box[0] = (max(0, c - keep // 2), max(0, c - keep // 2) + keep)
sl = tuple(slice(a, b) for a, b in box)
hu = np.ascontiguousarray(hu[sl])
origin = tuple(b[0] * s for b, s in zip(box, sp))           # array-frame mm (z, y, x)

SUB = "sub" in variant          # v2sub_hybrid: sub-voxel SDFs from the continuous logits
import os
CACHE = Path("/home/user/hu_exp/cache") / f"{name}.{variant}.npz"
if CACHE.exists():
    _c = np.load(CACHE); L, win, own = _c["L"], _c["win"], _c["own"]
else:
    if variant.startswith("v2"):
        o = H.v2_fields(hu, body[sl], sp, subvoxel=SUB)
        if variant.endswith("sdf"):
            # logits ARE the sub-voxel SDFs (mm / 2): the margin is linear in distance near
            # every surface, so its gradient (sdfview's shading normal) is well defined
            S = o["sdf_sub"]; L = S / 2.0
            del o
            win = L.argmax(0)
        else:
            L = o["mrf"] if variant.endswith("mrf") else o["hybrid"]
            del o
            win = L.argmax(0)
            S = H.subvoxel_sdf_stack(L, sp, narrow=6.0) if SUB else H.sdf_stack(win, K, sp)
    else:
        hs = ndi.gaussian_filter(hu, (0.0, 0.7, 0.7))
        sig = H.noise_sigma(hs)
        L = H.hu_logits(hs, sig)
        if variant != "hu_smooth":
            L = H.edge_temper(L, hs, sig, sp)
            L = H.mrf(L, beta=2.0, iters=3)
        win = L.argmax(0)
        S = H.sdf_stack(win, K, sp)
        if variant == "hybrid":
            L = L + H.smooth_sdf(S, sp, 1.5) / 2.0
            win = L.argmax(0)
            S = H.sdf_stack(win, K, sp)
    own = np.abs(np.take_along_axis(S, win[None].astype(np.int64), 0)[0])
    del S
    CACHE.parent.mkdir(exist_ok=True)
    np.savez(CACHE, L=L, win=win, own=own)

CLIP = float(os.environ.get("RF_CLIP", "24"))   # default 24: smooth field view out to the floor (see README)
ROLL = os.environ.get("RF_ROLLOFF", "")
if ROLL:
    # smooth saturating map into the clip, on winner-relative logits (softmax is shift
    # invariant): monotone, so ranks and zero crossings are kept; no hard kink at the clip
    Lr = L - L.max(0, keepdims=True)
    if ROLL == "tanh":
        L = CLIP * np.tanh(Lr / CLIP)
    elif ROLL.startswith("ease"):
        a = CLIP / 2.0; R = a + 2 * (CLIP - a)          # linear to clip/2, C1 quadratic to clip at R
        x = np.abs(Lr); y = np.where(x <= a, x, np.where(x >= R, CLIP, a + (x - a) - (x - a) ** 2 / (2 * (R - a))))
        L = -y
    L = L.astype(np.float32)
code = rf.encode(torch.from_numpy(np.ascontiguousarray(L)), depth=6, clip=CLIP, gap_range=max(64.0, CLIP))
code.labels = list(range(1, K + 1))
# geometry: array axes (z, y, x); duckn/LPS wants world vectors. Use z->S, y->P, x->L.
dirs = ((0.0, 0.0, sp[0]), (0.0, sp[1], 0.0), (sp[2], 0.0, 0.0))
org = (origin[2], origin[1], origin[0])
code.geometry = rf.Geometry(shape=hu.shape, directions=dirs, origin=org)
store = outd / (f"{name}.{variant}" + ("" if CLIP == 8 else f"_c{CLIP:g}") + (f"_{ROLL}" if ROLL else "") + ".duckn")
if store.exists(): shutil.rmtree(store)
rf.store.write_parts(store, [rf.Part(code, name=f"hu_{variant}")], centering="cell")

TRUNC = 4.0
dist = np.round(255 * (1 - np.minimum(own, TRUNC) / TRUNC)).astype(np.uint8)
root = zarr.open_group(str(store), mode="r+")
g = root["parts/0"]
ga = dict(g.attrs); ga["duckn"]["extensions"]["ranked"].update(distance_max=255, distance_truncation=TRUNC)
g.attrs.update(ga)
ranks_attrs = dict(g["ranks"].attrs)
dattrs = json.loads(json.dumps(ranks_attrs))
dattrs["duckn"]["axes"] = dattrs["duckn"]["axes"][1:]        # drop the list axis
arr = g.create_array("distance", shape=dist.shape, dtype="uint8", chunks=(64, 64, 64),
                     compressors=zarr.codecs.ZstdCodec(level=9), attributes=dattrs)
arr[:] = dist
COL = {"lung": "#e8a0a8", "fat": "#f2d16b", "fluid": "#7cc4e8", "soft": "#c0504d",
       "contrast": "#ff2a2a", "cancellous": "#e6d3a8", "cortical": "#fbf8ef"}
segs = [{"id": "air", "name": "Air", "label_values": [1], "role": "background"},
        {"id": "bone", "name": "Bone (any)", "members": ["cancellous", "cortical"]}]
for i, n in enumerate(H.NAMES):
    if n == "air": continue
    segs.append({"id": n, "name": n.capitalize() + " (HU band)", "label_values": [i + 1], "color": COL[n]})
ra = dict(root.attrs)
ra["duckn"]["extensions"]["seg"] = {"version": "0.9", "segments": segs}
root.attrs.update(ra)
# the HU image for the cut face, same placement
img = outd / f"{name}.ct.zarr"
if img.exists(): shutil.rmtree(img)
ia = zarr.create_array(str(img), shape=hu.shape, dtype="int16", chunks=(64, 64, 64),
                       compressors=zarr.codecs.ZstdCodec(level=5), attributes=dattrs)
ia[:] = np.round(hu).astype(np.int16)
print(store, sum(f.stat().st_size for f in store.rglob("*") if f.is_file()) / 1e6, "MB", hu.shape)
