# rankfield and nnU-Net's predictor

This page is for nnU-Net maintainers, and for coding agents working on their behalf, who are
reworking nnU-Net's inference and want rankfield to keep working with it. It says where in the
predictor rankfield attaches, what it needs at that point and why, gives code that does it
with today's nnU-Net, and reports what that gives on real TotalSegmentator logits.

[overview.md](overview.md) explains rankfield in one page; [format.md](format.md) is the
specification. labelfield's [nnunet.md](https://github.com/mhalle/labelfield/blob/main/docs/nnunet.md)
covers the export step, which rankfield's restore also replaces.

## What rankfield does with nnU-Net's output

nnU-Net's predictor ends with a logit field, `(K, *model_shape)`, which the export resamples
to the image grid and collapses to labels. rankfield takes that field before it is collapsed
and keeps, per voxel, the few classes that can still win and how far each trails the winner,
one byte each (`encode`). From that it can later produce labels on any grid, at either
interpolation, as well as margins, signed fields and probabilities, without the network
(`restore` and the decoders). The labels it restores agree with the export's to a measured
tolerance (below).

So rankfield is a **consumer of the finished logits**. It does not change how they are
computed; it needs to see them once, in a defined state, before the argmax.

## Where it attaches today

In nnU-Net master (`44afe40`, `nnunetv2/inference/predict_from_raw_data.py`), the logits are
finished in three steps:

1. `_internal_predict_sliding_window_return_logits` adds each tile's prediction, times the
   Gaussian, into `predicted_logits` (fp16), adds the Gaussian into `n_predictions` (fp16), and
   divides the first by the second.
2. `_internal_maybe_mirror_and_predict` averages the mirrored predictions inside each tile.
3. `predict_logits_from_preprocessed_data` adds each fold's result on the CPU and divides by
   the number of folds.

The return value of `predict_logits_from_preprocessed_data` is what rankfield encodes, with the
case's `props` for the geometry. That is the attachment point the code below uses.

## What rankfield needs, and why

| Need | Why |
|---|---|
| **The finished logits**: after the division by the Gaussian weight sum, the mirror average and the fold average | rankfield stores logit *differences*. A per-voxel positive scale, such as an undivided Gaussian-weighted sum, leaves the argmax alone but changes every stored gap. |
| **Raw logits, not softmax or sigmoid outputs** | The gaps and the probabilities rankfield gives back are defined on logits. Region (sigmoid) models are encoded from the raw logit too (`encode_regions`, decision at 0). |
| **At least fp16 precision** | Near a boundary the gap byte resolves a few thousandths of a logit. fp16, which nnU-Net accumulates in today, already steps by 0.0078 between 8 and 16; bf16 would step by 0.0625 there and an 8-bit format by more, which would decide boundary voxels. |
| **The case's geometry**: `spacing`, `shape_before_cropping`, `bbox_used_for_cropping`, `shape_after_cropping_and_before_resampling`, `transpose_forward`, and the reader's world placement (`nibabel_stuff` or `sitk_stuff`) | The stored field carries a frame that says how the model grid was made from the image grid (crop, then voxel-center resample) and where the image sits in the world. That is what lets a later restore put labels exactly where nnU-Net's export puts them, onto the same grid or another one. |
| **The label of each channel** | `dataset.json`'s labels (consecutive, so the channel index), or `regions_class_order` for region models. |
| **Whole Z slabs, in order, if not the whole volume** | See below. |

### Slabs instead of the whole volume

The encoder already works in Z slabs on the logits' own device, within a memory budget
(`encode(..., memory_budget=...)`; `slab_bytes` gives the cost, about 18 bytes per class per
voxel of the slab), and the bytes it writes do not depend on the slab size
(`tests/test_encode.py::test_slabbing_does_not_change_the_result`). It copies only the
compact planes to the host. So a predictor that never holds the whole `(K, *model_shape)`
field can still feed it, if it can hand over **finished Z slabs in order**:

- For a softmax model, each slab also needs the **winner map (argmax) of the plane before and
  the plane after it**. The keep rule keeps every class that wins at a voxel or at any of its
  26 neighbors, so a slab's edge voxels look one plane past it. The argmax of those planes is
  enough to choose what is kept there; the rule's last part, which looks between samples, reads the
  logits of two planes more, and `rankfield.Encoder` keeps those itself.
- For a region model, no neighbor plane is needed.

A slab is finished when every tile that overlaps it has been added and divided by the weight
sum (and, with several folds, when every fold has done so). `rankfield.Encoder` takes exactly
that: `put` a plane `(K, Y, X)` or a slab `(K, n, Y, X)` at a time, in z order, then `close`.
It encodes each slab as soon as the plane after it has arrived, keeping only that plane's
winners for the halo. To keep what could win between samples it also holds a copy of the logits of
two planes, and writes each plane two later. The result is byte for byte `encode` on the whole volume, meta
included (`encode` is now the whole volume put at once). `RegionEncoder` is the same for
`encode_regions`.

## The hook in nnU-Net's streaming predictor

nnU-Net master now has `nnUNetPredictorStreaming`, which never builds the logit volume.
[contrib/nnunet](../contrib/nnunet/README.md) adds the slab callback described above to it, as a
patch for nnU-Net (`source_plane_sink`): every finished model-grid slice is handed over in order,
normalized, mirror- and fold-averaged, with the output layer applied, in fp32 on the device. The
same folder has `RankfieldSink`, which feeds `rankfield.Encoder` and places the field as
`encode_nnunet` does. Tested on CPU:

- the streamed field is byte for byte `encode_nnunet` on the slices handed over, for every slab
  axis, both rings and a region model;
- restored onto `"input"`, it differs from nnU-Net's segmentation only at near-ties;
- the segmentation is the same with and without the sink.

The sink attaches before the export's resampling, so nnU-Net's fused Triton emit still runs.
Its probability writer, a different hook on the image grid, turns that kernel off.

## The code, with today's nnU-Net

This is `encode_nnunet` in [contrib/nnunet/rankfield_sink.py](../contrib/nnunet/rankfield_sink.py),
which also gives properties without the reader's record (an in-memory array) the array's own
index frame.

```python
import nibabel as nib
import numpy as np
import rankfield as rf


def canonical_geometry(props, transpose_forward):
    """Where nnU-Net's array (after the reader and transpose_forward) sits in the world, as a
    rankfield Geometry (LPS millimeters, one direction row per array axis), and the image's
    original orientation code."""
    if "nibabel_stuff" in props:          # NibabelIO(WithReorient): RAS affine, array axes reversed
        nb = props["nibabel_stuff"]
        a = np.asarray(nb.get("reoriented_affine", nb["original_affine"]), float)
        lps = np.diag([-1.0, -1.0, 1.0])
        rows = [lps @ a[:3, 2], lps @ a[:3, 1], lps @ a[:3, 0]]
        origin = lps @ a[:3, 3]
        code = "".join(nib.aff2axcodes(nb["original_affine"]))
    else:                                 # SimpleITKIO: LPS, array (z, y, x) from index (x, y, z)
        st = props["sitk_stuff"]
        d = np.asarray(st["direction"], float).reshape(3, 3)
        sx, sy, sz = st["spacing"]
        rows = [d[:, 2] * sz, d[:, 1] * sy, d[:, 0] * sx]
        origin = np.asarray(st["origin"], float)
        ras = np.eye(4)
        ras[:3, :3] = np.diag([-1.0, -1.0, 1.0]) @ d
        code = "".join(nib.aff2axcodes(ras))
    rows = [rows[i] for i in transpose_forward]
    return rf.Geometry(shape=tuple(int(n) for n in props["shape_before_cropping"]),
                       directions=tuple(tuple(float(v) for v in r) for r in rows),
                       origin=tuple(float(v) for v in origin)), code


def encode_nnunet(logits, plans_manager, configuration_manager, label_manager, props, *, depth=6):
    """The finished logits of one case (the return value of predict_logits_from_preprocessed_data)
    -> a RankField whose restore onto "input" lands where nnU-Net's export puts its labels."""
    spacing = tuple(float(props["spacing"][i]) for i in plans_manager.transpose_forward)
    model_spacing = tuple(float(s) for s in configuration_manager.spacing)
    if len(model_spacing) == 2:                                        # 2d configurations
        model_spacing = (spacing[0], *model_spacing)
    model_shape = tuple(int(n) for n in logits.shape[1:])
    start = [int(lo) for lo, _ in props["bbox_used_for_cropping"]]
    crop = rf.Grid(shape=tuple(int(n) for n in props["shape_after_cropping_and_before_resampling"]),
                   spacing=spacing, origin=tuple(i * s for i, s in zip(start, spacing)))
    canonical, orientation = canonical_geometry(props, plans_manager.transpose_forward)
    frame = rf.Frame(source=rf.Grid(shape=canonical.shape, spacing=spacing),
                     model_source=crop,                  # nnU-Net crops to nonzero, then resamples
                     model_shape=model_shape, model_spacing=model_spacing,
                     convention="center",                # skimage resize / zoom(grid_mode=True)
                     canonical=canonical, original_orientation=orientation)
    if label_manager.has_regions:
        code = rf.encode_regions(logits)
        code.labels = [int(c) for c in label_manager.regions_class_order]
    else:
        code = rf.encode(logits, depth=depth)
        code.labels = list(range(int(logits.shape[0])))    # nnU-Net's labels are consecutive
    # the model grid in the world: it spans the crop's outer faces (voxel-center rule)
    step = [c * s / m for c, s, m in zip(crop.shape, spacing, model_shape)]
    first = [(i + 0.5 * c / m - 0.5) * s for i, c, m, s in zip(start, crop.shape, model_shape, spacing)]
    code.geometry = canonical.regrid(model_shape, step, offset=first)
    code.frame = frame.to_meta()
    return code
```

`rf.restore([rf.Part(field=code)], grid="input")` then gives labels on nnU-Net's array grid (the
uncropped image, in `transpose_forward` order; transpose back with `transpose_backward` to get the
export's array). `grid=` a spacing or a `Grid` restores elsewhere, and `rf.store.write_parts` (the
`store` extra) writes the field, with its frame, to a portable zarr store.

Notes on the code:

- `convention="center"` with `model_source` set to the crop is what makes the restore invert
  nnU-Net's preprocessing exactly: the frame maps an image index through the crop offset and then
  through the voxel-center rule (`Mapping.center`) onto the model grid.
- `code.geometry` places the stored array, the model grid, in the world. Under the voxel-center
  rule the model grid spans the crop's outer faces, so its voxel 0 is half a model voxel in from
  the crop's corner. The restore onto `"input"` uses the frame, not this; a reader without the
  frame uses this.
- The restore's interpolation is one choice for all axes. nnU-Net master's export uses nearest
  along the axis it resamples separately (`order_z=0`), so on thick-slice images the two differ by
  design (measured below). nnU-Net's reworked inference interpolates linearly before taking
  labels; if it does so on every axis with the voxel-center rule, that difference goes away.

## Measured on real logits

Measured 2026-10-08 with rankfield 0.3.11 against nnU-Net master (`44afe40`), on the logits
labelfield's [nnunet.md](https://github.com/mhalle/labelfield/blob/main/docs/nnunet.md) uses:
two clinical CTs (0.70 x 0.70 x 2.5 mm, stored LPS, and 0.70 x 0.70 x 1.25 mm, stored LAS) through
two TotalSegmentator models (organs at 1.5 mm, 25 classes; total at 3 mm, 118 classes), run with
nnU-Net's own preprocessing and prediction. Each case was encoded with `encode_nnunet` exactly as
printed above (default depth 6) and restored onto `"input"` with linear interpolation.

**Placement.** The canonical geometry's eight corner voxel centers equal the original image's
(from its NIfTI affine) to 0.000 mm on both CTs, so the reorientation, the axis reversal and the
LPS conversion are right. The LAS case also exercises a flip.

**Agreement.** References are computed from the full logits with labelfield: trilinear on every
axis (what rankfield's restore approximates), and nnU-Net's own per-axis rule (identical to
nnU-Net's export on these cases, shown in labelfield's page). "Worst structure" is the largest
volume change of any structure of at least 1000 voxels.

| CT spacing (mm) | Model, K | rankfield vs full-logit trilinear | rankfield vs nnU-Net export | full-logit trilinear vs nnU-Net export |
|---|---|---|---|---|
| 0.70 x 0.70 x 2.5 | organs, 25 | 0.0017 % of voxels, worst structure 0.07 % | 0.143 % | 0.143 % |
| 0.70 x 0.70 x 2.5 | total, 118 | 0.0093 %, worst 0.14 % | 0.92 % | 0.92 % |
| 0.70 x 0.70 x 1.25 | organs, 25 | 0.0011 %, worst 0.04 % | 0.0011 % | 0 |
| 0.70 x 0.70 x 1.25 | total, 118 | 0.0063 %, worst 2.9 % | 0.0063 % | 0 |

- rankfield's own error, against the full logits, is 0.001 % to 0.009 % of voxels. The 2.9 % is
  `rib_left_8` gaining 290 of 10,222 voxels, mostly from `rib_left_7` (1.5 %): adjacent thin
  structures on a 3 mm grid trading boundary voxels, the case
  [format.md](format.md#what-the-keep-rule-does-not-promise) describes.
- On the thick-slice CT, nnU-Net's export interpolates along the slice axis by nearest neighbor
  and rankfield linearly. That choice, not the encoding, is almost all of the difference from the
  export: the last column is the same comparison between two restores of the full logits. With the
  118-class model it moves one structure's volume by 14.8 %. An export that interpolates linearly
  on every axis, as nnU-Net's reworked inference is to do, would leave only rankfield's own error
  (the first column).
- On the CT where nnU-Net resamples trilinearly, the export and the full-logit trilinear labels
  are identical, so rankfield's difference from the export is its own error.

**Size and time** (Apple M2, 16 GB, torch 2.14.1; each case in a fresh process, so the first
Metal call includes compiling its kernel). Stored size is the raw planes, before the zarr store's
compression.

| CT spacing (mm) | Model, K | fp16 logits | Encoded | Encode CPU / Metal | Restore CPU / Metal |
|---|---|---|---|---|---|
| 0.70 x 0.70 x 2.5 | organs, 25 | 619 MB | 161 MB | 5.1 s / 1.1 s | 4.1 s / 0.10 s |
| 0.70 x 0.70 x 2.5 | total, 118 | 367 MB | 20 MB | 1.6 s / 0.3 s | 9.3 s / 0.14 s |
| 0.70 x 0.70 x 1.25 | organs, 25 | 884 MB | 230 MB | 7.4 s / 1.3 s | 8.3 s / 0.17 s |
| 0.70 x 0.70 x 1.25 | total, 118 | 520 MB | 29 MB | 2.3 s / 0.4 s | 24.1 s / 0.21 s |

- CPU and Metal encodes produced identical rank and gap planes, and CPU and Metal restores
  identical labels, in every case.
- The encoded size depends on depth, not on K: 13 bytes a voxel at depth 6 (ranks, gaps and the
  uint16 tail), against 2 bytes per class per voxel for fp16 logits.
- The CPU restore is slower than labelfield's CPU restore from the full logits, which prunes
  classes per model cell and took 2 to 5 s on these cases. On a GPU both take a fraction of a
  second.

## What to keep possible

For rankfield to attach to a reworked predictor, it needs one of:

1. **The finished field**, as today: the return value of a function like
   `predict_logits_from_preprocessed_data`, normalized and ensembled, on any device. Nothing else
   changes.
2. **A slab callback**: called once per finished slice or slab, in order, with its normalized
   logits on the device. rankfield encodes each slab in place and keeps only the compact planes
   (`rankfield.Encoder`); `source_plane_sink` in [contrib/nnunet](../contrib/nnunet/README.md) is
   this callback for `nnUNetPredictorStreaming`.

Either way: logits at fp16 or better, after the Gaussian normalization and the mirror and fold
averages, and the case's `props`. For rankfield's restore to reproduce the new export's labels, it
also needs to know the export's coordinate rule: the voxel-center rule (`convention="center"`, what
nnU-Net resamples with today) or the corner rule (`"corner"`); the frame records either. If the predictor collapses the logits to labels inside the tile
loop, a hook just before that collapse, at slab granularity, is the one rankfield needs.
