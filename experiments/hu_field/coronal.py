import numpy as np, torch, rankfield as rf, sys, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/home/user/rankfield/experiments/hu_field"); import hufield as H
c = np.load("/home/user/hu_exp/cache/lidc_idri_LIDC-IDRI-0128.v2sub_hybrid.npz"); L = c["L"]
y = L.shape[2] // 2 + 20
slab = np.ascontiguousarray(L[:, :, y - 1:y + 2, :])            # coronal slab, (K, Z, 3, X)
code = rf.encode(torch.from_numpy(slab), depth=6, clip=24.0, gap_range=64.0)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
for a, name in zip(ax, ["lung", "soft", "fat"]):
    m = rf.margin(code, H.NAMES.index(name))[:, 1, :]
    im = a.imshow(m[::-1], cmap="RdBu_r", vmin=-12, vmax=12, aspect=1.25 / 0.85, interpolation="bilinear")
    a.contour(m[::-1], levels=[0], colors="k", linewidths=0.5)
    a.set_title(f"{name}: margin (logits), coronal", fontsize=10); a.set_xticks([]); a.set_yticks([])
fig.colorbar(im, ax=ax, shrink=0.85, label="margin, logits (clip 24; colour clamped at ±12)")
fig.savefig("/home/user/render/coronal_margins.png", dpi=150)
