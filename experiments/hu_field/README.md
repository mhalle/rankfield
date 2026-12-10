# HU-band rankfields for CT (exploratory)

Not part of the package. A rankfield built from CT intensities instead of a model:
8 HU-band tissue classes, logits = -1.7 * (HU distance outside the band) / noise sigma, plus
denoising, edge tempering, mean-field MRF, per-class signed distance fields (full float until
`rankfield.encode`), an HU+SDF hybrid, and a two-level hierarchy (gas / non-bone / bone).

- `hufield.py`  logits and helpers
- `run.py VOLS NAME OUT`  one scan through every variant: encode, store, measure
- `figs.py VOLS OUT FIGDIR`  figures

Volumes are int16 HU `.npy` plus `meta.json` (spacing, scanner), made from IDC series with
idc-index + pydicom.
