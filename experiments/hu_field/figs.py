"""Figures from run.py's outputs. usage: python figs.py VOLS OUT FIGDIR"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
sys.path.insert(0, str(Path(__file__).parent))
import hufield as H

vols, outd, figd = map(Path, sys.argv[1:4]); figd.mkdir(parents=True, exist_ok=True)
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 8.5,
                     "axes.titlecolor": INK, "figure.dpi": 150, "savefig.bbox": "tight"})
cmap_lab = ListedColormap(CAT); norm_lab = BoundaryNorm(np.arange(-0.5, 8.5), 8)
cmap_m = plt.get_cmap("Blues")
runs = [json.load(open(p)) for p in sorted(outd.glob("*.json"))]
order = ["tcga_lihc", "c4kc_kits", "pancreas_ct", "ct_colonography", "lidc_idri", "nlst"]
runs.sort(key=lambda r: (order.index(r["meta"]["collection"]), r["name"]))
short = {r["name"]: f'{r["meta"]["collection"]} {r["meta"]["patient"][-6:]}' for r in runs}


def label_legend(fig):
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(CAT, H.NAMES)], loc="lower center",
               ncol=8, frameon=False, bbox_to_anchor=(0.5, -0.02))


def off(ax): ax.set_xticks([]); ax.set_yticks([])


# 1. per-scan gallery: HU, labels, leads for each variant
V = [("hu_raw", "HU bands, raw"), ("hu_smooth", "denoised"), ("hu_edge", "+ edge temper"),
     ("hu_mrf", "+ MRF"), ("sdf", "SDF (lead ≈ mm)"), ("hybrid", "HU + smoothed SDF"), ("hier", "hierarchical")]
for r in runs:
    s = np.load(outd / f'{r["name"]}.slices.npz')
    body = s["body"]
    fig, axs = plt.subplots(2, 5, figsize=(13, 5.6))
    axs = axs.ravel()
    axs[0].imshow(np.clip(s["hu"], -1000, 1000), cmap="gray", vmin=-1000, vmax=600); axs[0].set_title("CT (HU −1000..600)")
    axs[1].imshow(s["hu_mrf_win"], cmap=cmap_lab, norm=norm_lab, interpolation="nearest"); axs[1].set_title("labels (denoised + MRF)")
    for ax, (k, t) in zip(axs[2:9], V):
        im = ax.imshow(np.where(body, np.minimum(s[f"{k}_lead"], 8), np.nan), cmap=cmap_m, vmin=0, vmax=8)
        ax.set_title(f"lead: {t}")
    # ambiguity: runner-up class where the (denoised) lead < 1
    amb = np.where((s["hu_smooth_lead"] < 1) & body, s["hu_smooth_second"], -1).astype(float)
    amb[amb < 0] = np.nan
    axs[9].imshow(s["hu"], cmap="gray", vmin=-1000, vmax=600, alpha=0.35)
    axs[9].imshow(amb, cmap=cmap_lab, norm=norm_lab, interpolation="nearest"); axs[9].set_title("runner-up where lead < 1 (denoised)")
    for a in axs: off(a)
    fig.subplots_adjust(left=0.01, right=0.9, wspace=0.04, hspace=0.18)
    cax = fig.add_axes([0.915, 0.3, 0.008, 0.45])
    cb = fig.colorbar(im, cax=cax); cb.set_label("winner's lead, logits (clip 8)")
    m = r["meta"]
    fig.suptitle(f'{short[r["name"]]}: {m["manufacturer"]} {m["model"]}, kernel {m["kernel"] or "?"}, '
                 f'contrast {m["contrast"] or "none listed"}, σ {r["sigma_raw"]:.0f}→{r["sigma_smooth"]:.0f} HU', color=INK, fontsize=10)
    label_legend(fig)
    fig.savefig(figd / f'gallery_{r["name"]}.png'); plt.close(fig)

# 2. cross-scan HU histograms with the band boundaries
fig, ax = plt.subplots(figsize=(9, 3.6))
edges = np.arange(-1100, 1300, 5)
peaks = {}
for i, r in enumerate(runs):
    hu = np.load(vols / f'{r["name"]}.npy')[::3, ::2, ::2].astype(np.float32)
    b = H.body_mask(hu)
    h, _ = np.histogram(hu[b], edges, density=True)
    ax.plot(edges[:-1] + 2.5, h, lw=1.2, label=short[r["name"]], color=CAT[i % 8])
    c = edges[:-1] + 2.5
    pk = {}
    for nm, lo, hi in [("lung", -950, -500), ("fat", -190, -30), ("soft", 0, 100)]:
        sel = (c > lo) & (c < hi); pk[nm] = float(c[sel][np.argmax(h[sel])])
    peaks[r["name"]] = pk
for _, lo, hi in H.BANDS:
    for v in (lo, hi):
        if abs(v) < 5000: ax.axvline(v, color="#c2c2c2", lw=0.6, ls="--")
ax.set_yscale("log"); ax.set_xlim(-1100, 1300); ax.set_ylim(1e-6, 2e-2)
ax.set_xlabel("HU"); ax.set_ylabel("density (body voxels, log)")
ax.set_title("Body HU histograms per scan; dashed lines are the band edges")
ax.legend(frameon=False, fontsize=7, ncol=2)
fig.savefig(figd / "hist_bands.png"); plt.close(fig)

# 3. storage bars
keys = ["hu_raw", "hu_raw_d3", "hu_smooth", "hu_mrf", "sdf", "hybrid", "hier"]
fig, ax = plt.subplots(figsize=(9, 3.4))
x = np.arange(len(runs)); w = 0.09
for j, k in enumerate(keys):
    vals = [r["variants"][k]["store_bytes"] / r["baseline"]["hu_int16_zstd"] for r in runs]
    ax.bar(x + (j - 3) * w, vals, w * 0.85, color=CAT[j], label=k)
ax.axhline(1, color=INK, lw=0.8, label="1.0 = int16 HU, zstd-9")
ax.set_xticks(x, [short[r["name"]] for r in runs], rotation=15)
ax.set_ylabel("store size / compressed HU")
ax.set_title("rankfield store (zarr, zstd-9) relative to the CT it came from")
ax.legend(frameon=False, ncol=4, fontsize=7, loc="upper left"); ax.set_ylim(0, 4.8)
fig.savefig(figd / "storage.png"); plt.close(fig)

# 4. SDF quantization (pooled) and HU-implied distance vs true distance
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
q = np.concatenate([np.load(p) for p in outd.glob("*.sdf_quant.npy")], 1)
ex, de = -q[0], -q[1]
bins = np.logspace(-2, np.log10(70), 40)
idx = np.digitize(ex, bins)
med = [np.median(np.abs(de - ex)[idx == i]) if (idx == i).sum() > 20 else np.nan for i in range(1, len(bins))]
p99 = [np.percentile(np.abs(de - ex)[idx == i], 99) if (idx == i).sum() > 20 else np.nan for i in range(1, len(bins))]
axs[0].loglog(bins[1:], med, color=CAT[0], lw=2, label="median |error|")
axs[0].loglog(bins[1:], p99, color=CAT[1], lw=2, label="p99 |error|")
axs[0].set_xlabel("exact deficit (logits; ×2 = mm for the SDF field)"); axs[0].set_ylabel("|decoded − exact|")
axs[0].set_title("SDF field: gap-byte quantization error by distance"); axs[0].legend(frameon=False)
axs[0].grid(True, color=GRID, lw=0.5)
dp = [np.load(p) for p in outd.glob("*.dist_pairs.npz")]
dh = np.concatenate([d["d_hu"] for d in dp]); dt = np.concatenate([d["true_d"] for d in dp])
ok = np.isfinite(dh) & (dt > 0)
ub = np.unique(np.round(dt[ok], 2))
ub = ub[[((np.round(dt[ok], 2) == u).sum() > 200) for u in ub]][:12]
mids, lo_, md_, hi_ = [], [], [], []
for u in ub:
    v = dh[ok][np.round(dt[ok], 2) == u]
    mids.append(u); lo_.append(np.percentile(v, 25)); md_.append(np.median(v)); hi_.append(np.percentile(v, 75))
axs[1].fill_between(mids, lo_, hi_, color=CAT[0], alpha=0.2, lw=0, label="interquartile")
axs[1].plot(mids, md_, "o-", color=CAT[0], lw=2, ms=4, label="median")
axs[1].plot([0.1, 4], [0.1, 4], color=INK, lw=0.8, label="y = x")
axs[1].set_yscale("log"); axs[1].set_xlim(0, 4)
axs[1].set_xlabel("true distance to label surface (mm, EDT; discrete voxel distances)"); axs[1].set_ylabel("HU gap / |∇HU|  (mm)")
axs[1].set_title("HU-implied distance vs true distance"); axs[1].legend(frameon=False)
axs[1].grid(True, color=GRID, lw=0.5)
fig.savefig(figd / "sdf_quant_and_distance.png"); plt.close(fig)
from scipy.stats import spearmanr
rho = float(spearmanr(dt[ok][::7], dh[ok][::7]).correlation)

# 5. restore zoom + hierarchy maps for one abdominal scan
for r in runs:
    s = np.load(outd / f'{r["name"]}.slices.npz')
    if "restore_lin" not in s: continue
    Y, X = s["hu"].shape
    cy, cx = Y // 2, X // 2
    win = (slice(cy - 40, cy + 40), slice(cx - 40, cx + 40))
    win2 = (slice(2 * (cy - 40), 2 * (cy + 40)), slice(2 * (cx - 40), 2 * (cx + 40)))
    fig, axs = plt.subplots(1, 4, figsize=(11, 3))
    axs[0].imshow(s["hu"][win], cmap="gray", vmin=-200, vmax=300); axs[0].set_title("CT, 80×80 voxel crop")
    axs[1].imshow(s["hybrid_win"][win], cmap=cmap_lab, norm=norm_lab, interpolation="nearest"); axs[1].set_title("hybrid labels, native grid")
    axs[2].imshow(s["restore_nn"][win2] - 1, cmap=cmap_lab, norm=norm_lab, interpolation="nearest"); axs[2].set_title("restore 2×, nearest")
    axs[3].imshow(s["restore_lin"][win2] - 1, cmap=cmap_lab, norm=norm_lab, interpolation="nearest"); axs[3].set_title("restore 2×, linear (deficits)")
    for a in axs: off(a)
    fig.savefig(figd / f'restore_{r["name"]}.png'); plt.close(fig)
    if "hier_m1" in s:
        fig, axs = plt.subplots(1, 4, figsize=(11, 3))
        b = s["body"]
        for ax, (k, t) in zip(axs, [("hier_m1", "level 1 lead: gas / non-bone / bone"), ("hier_m2", "level 2 lead within group"),
                                     ("hier_lead", "flattened leaf lead"), ("hu_smooth_lead", "flat 8-class lead")]):
            ax.imshow(np.where(b, np.minimum(s[k], 8), np.nan), cmap=cmap_m, vmin=0, vmax=8); ax.set_title(t); off(ax)
        fig.savefig(figd / f'hier_{r["name"]}.png'); plt.close(fig)
    if "group_sdf_dec" in s:
        fig, axs = plt.subplots(1, 2, figsize=(6.5, 3))
        for ax, k, t in [(axs[0], "group_sdf_true", "non-bone union: true SDF (mm)"), (axs[1], "group_sdf_dec", "decode_groups on SDF store")]:
            ax.imshow(np.clip(s[k], -8, 8), cmap="RdBu", vmin=-8, vmax=8); ax.set_title(t); off(ax)
        fig.savefig(figd / f'groupsdf_{r["name"]}.png'); plt.close(fig)

json.dump(dict(peaks=peaks, dist_corr=rho), open(figd / "derived.json", "w"), indent=1)
print("figs ok", rho)

# 6. summary table (CSV) for the report
import csv
with open(figd / "summary.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scan", "kernel", "contrast", "sigma_raw", "sigma_smooth", "amb_raw", "amb_smooth", "amb_mrf", "amb_sdf", "amb_hybrid",
                "hu_zstd_MB", "store_raw_MB", "store_smooth_MB", "store_sdf_MB", "store_hybrid_MB", "label_zstd_MB",
                "soft_meanHU", "fat_peak", "soft_peak", "lung_peak", "contrast_frac", "hier_agree", "lvl1_from_leaves_sign", "sdf_union_sign_min"])
    for r in runs:
        v = r["variants"]; pk = peaks[r["name"]]
        w.writerow([short[r["name"]], r["meta"]["kernel"], r["meta"]["contrast"] or "-", round(r["sigma_raw"]), round(r["sigma_smooth"]),
                    *[round(100 * v[k]["amb_body"], 1) for k in ("hu_raw", "hu_smooth", "hu_mrf", "sdf", "hybrid")],
                    round(r["baseline"]["hu_int16_zstd"] / 1e6, 1),
                    *[round(v[k]["store_bytes"] / 1e6, 1) for k in ("hu_raw", "hu_smooth", "sdf", "hybrid")],
                    round(v["hybrid"]["label_zstd"] / 1e6, 2),
                    round(v["hu_smooth"]["class_meanhu"]["soft"]), pk["fat"], pk["soft"], pk["lung"],
                    round(100 * v["hu_smooth"]["class_frac"]["contrast"], 1), round(100 * r["hier"]["agree_flat"], 2),
                    round(100 * r["hier"]["groups_from_leaves_vs_level1"]["sign_agree"], 3),
                    round(100 * min(x["sign_agree"] for x in r["sdf_group_check"].values()), 3)])
print(open(figd / "summary.csv").read())
