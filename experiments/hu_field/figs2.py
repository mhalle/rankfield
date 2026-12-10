"""Before/after figures for round 2. usage: python figs2.py OUT1 OUT2 FIGDIR"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
sys.path.insert(0, str(Path(__file__).parent))
import hufield as H
o1, o2, fd = map(Path, sys.argv[1:4]); fd.mkdir(parents=True, exist_ok=True)
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.titlecolor": INK, "axes.edgecolor": "#c2c2c2",
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2, "figure.dpi": 150, "savefig.bbox": "tight"})
cm = ListedColormap(CAT); nm = BoundaryNorm(np.arange(-0.5, 8.5), 8)
order = ["tcga_lihc", "c4kc_kits", "pancreas_ct", "ct_colonography", "lidc_idri", "nlst"]
runs = sorted([json.load(open(p)) for p in o2.glob("*.json")], key=lambda r: (order.index(r["meta"]["collection"]), r["name"]))
old = {r["name"]: json.load(open(o1 / f'{r["name"]}.json')) for r in runs}
NICE = {"tcga_lihc": "liver (TCGA-LIHC)", "c4kc_kits": "kidney (KiTS)", "pancreas_ct": "pancreas", "ct_colonography": "colonography",
        "lidc_idri": "chest (LIDC)", "nlst_107280": "chest NLST GE bone", "nlst_118375": "chest NLST B30f"}
def _nice(n):
    for k, v in NICE.items():
        if n.startswith(k):
            return v
    return n
short = {r["name"]: _nice(r["name"]) for r in runs}

# 1. before/after strip: one row per scan
fig, axs = plt.subplots(len(runs), 4, figsize=(11, 2.75 * len(runs)))
for i, r in enumerate(runs):
    s = np.load(o2 / f'{r["name"]}.slices.npz'); b = s["body"]
    row = axs[i]
    row[0].imshow(np.clip(s["hu"], -1000, 1000), cmap="gray", vmin=-1000, vmax=600)
    row[1].imshow(s["v1_win"], cmap=cm, norm=nm, interpolation="nearest")
    row[2].imshow(s["v2_hybrid_win"], cmap=cm, norm=nm, interpolation="nearest")
    im = row[3].imshow(np.where(b, np.minimum(s["v2_hybrid_lead"], 8), np.nan), cmap="Blues", vmin=0, vmax=8)
    row[0].set_ylabel(short[r["name"]], fontsize=8, color=INK)
    if i == 0:
        for a, t in zip(row, ["CT", "before: v1 hybrid labels", "after: v2 hybrid labels", "after: winner's lead (logits)"]):
            a.set_title(t)
    for a in row: a.set_xticks([]); a.set_yticks([])
fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(CAT, H.NAMES)], loc="lower center", ncol=8, frameon=False, bbox_to_anchor=(0.5, -0.005))
fig.subplots_adjust(wspace=0.03, hspace=0.06, bottom=0.03)
fig.savefig(fd / "r2_before_after.png"); plt.close(fig)

# 2. thin-rim fraction before/after for lung, fat, fluid, soft (pooled bars per class, per scan)
cls = ["lung", "fat", "fluid", "soft"]
fig, axs = plt.subplots(1, 4, figsize=(11, 2.8), sharey=True)
x = np.arange(len(runs))
for a, c in zip(axs, cls):
    bv = [100 * r_["v1_hybrid"]["thin"][c] for r_ in runs]; av = [100 * r_["variants"]["v2_hybrid"]["thin"][c] for r_ in runs]
    a.bar(x - 0.2, bv, 0.38, color="#c2c2c2", label="before (v1 hybrid)"); a.bar(x + 0.2, av, 0.38, color=CAT[0], label="after (v2 hybrid)")
    a.set_title(f"{c}: % of voxels in 1-voxel rims"); a.set_xticks(x, [short[r_["name"]] for r_ in runs], rotation=60, fontsize=6.5)
axs[0].set_ylabel("% of class voxels"); axs[0].legend(frameon=False, fontsize=7)
fig.savefig(fd / "r2_thin.png"); plt.close(fig)

# 3. table
import csv
rows = []
for r in runs:
    o = old[r["name"]]; v = r["variants"]["v2_hybrid"]; p = r["peaks"]; c = r["calib"]
    rows.append(dict(scan=short[r["name"]], fat_peak=p.get("fat"), soft_peak=p.get("soft"), lung_peak=p.get("lung"),
        scale=round(c["scale"], 3), offset=round(c["offset"], 1), air_lung=round(c["air_lung"]),
        amb_v1=round(100 * o["variants"]["hybrid"]["amb_body"], 1), amb_v2=round(100 * v["amb_body"], 1),
        store_v1_MB=round(o["variants"]["hybrid"]["store_bytes"] / 1e6, 1), store_v2_MB=round(v["store_bytes"] / 1e6, 1),
        hu_zstd_MB=round(o["baseline"]["hu_int16_zstd"] / 1e6, 1),
        soft_meanHU_v1=round(r["v1_hybrid"]["class_meanhu"]["soft"] or 0), soft_meanHU_v2=round(v["class_meanhu"]["soft"] or 0),
        fluid_frac_v1=round(100 * r["v1_hybrid"]["class_frac"]["fluid"], 1), fluid_frac_v2=round(100 * v["class_frac"]["fluid"], 1),
        lung_frac_v1=round(100 * r["v1_hybrid"]["class_frac"]["lung"], 1), lung_frac_v2=round(100 * v["class_frac"]["lung"], 1),
        contrast_frac_v1=round(100 * r["v1_hybrid"]["class_frac"]["contrast"], 1), contrast_frac_v2=round(100 * v["class_frac"]["contrast"], 1),
        changed=round(100 * r["changed_v1_v2"], 1), outside_v1=round(100 * r["outside_nonair_v1"], 2), outside_v2=round(100 * r["outside_nonair_v2"], 2),
        lead_err=round(v["lead_err_p99"], 3), agree=v["label_agree"]))
with open(fd / "r2_summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows: print(r)
