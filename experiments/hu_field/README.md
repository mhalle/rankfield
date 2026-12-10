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

## Rendering with sdfview

`export_store.py VOLS NAME OUTDIR [hybrid|hu_mrf|hu_smooth]` writes a ranked `.duckn` store that
mhalle/sdfview opens unchanged: rankfield's writer, plus a duckn `seg` block (names and colors, air
as background) and a `distance` array (|own SDF| mm, uint8, 4 mm truncation), and a CT array for
`?image=`. Put the output under sdfview's `src/public/demo/`, run `npx vite`, and open
`/view/?store=/demo/...duckn&image=/demo/...ct.zarr`. `render/` drives that page headless
(puppeteer-core + Chrome with SwiftShader): `run_scene.sh STORE OUT.png '{"show":[...], "alpha":..,
"beta":.., "radius":.., "cut":{...}, "image":true, "sliders":{...}}' [IMAGE]`.
