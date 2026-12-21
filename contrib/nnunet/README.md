# rankfield from nnU-Net's streaming predictor

nnU-Net's `nnUNetPredictorStreaming` never holds the `(num_classes, *model_shape)` logit volume,
so rankfield cannot encode its output after the fact. This folder lets it encode while the
prediction runs, one finished model-grid slice at a time, so the logit volume never exists here either.

| File | What it is |
|---|---|
| `source_plane_sink.patch` | The hook, for nnU-Net (against MIC-DKFZ/nnUNet `8a222aa`): `nnUNetPredictorStreaming.source_plane_sink`, with its tests. |
| `rankfield_sink.py` | `RankfieldSink`, the sink that feeds `rankfield.Encoder`, and `encode_nnunet`, the same for the whole-volume predictor. Both place the field so a restore onto `"input"` lands where nnU-Net's export puts its labels. |
| `test_rankfield_sink.py` | End to end on CPU with nnU-Net's own test models. It is skipped unless the patched nnU-Net is importable. |

## Use

```python
from nnunetv2.inference.predict_streaming import nnUNetPredictorStreaming
from rankfield_sink import RankfieldSink
import rankfield as rf

predictor = nnUNetPredictorStreaming(device=torch.device("cuda"))
predictor.initialize_from_trained_model_folder(model_dir, use_folds=(0,))
predictor.source_plane_sink = sink = RankfieldSink(predictor, depth=6)
segmentation = predictor.predict_single_case_streaming(["ct.nii.gz"])
rf.store.write_parts("ct.rankfield.zarr", [rf.Part(field=sink.last)])
```

For a batch, pass `on_field=lambda field, properties: ...` to receive each case's field as it
finishes.

## What the hook hands over, and what it costs

For each 3d case, the predictor calls `begin(slab_axis, source_shape, properties)`. Then, for every
source slice along the slab axis, in order, it calls `put(i, logits)` once the slice is final
(every tile that touches it has been added, from every fold). It ends with `finish()`, or with
`abort()` if the case fails. Each `logits` is `(C, n1, n2)` float32 on the device, with this processing:

- divided by the Gaussian weight sum (the same `normalized_source` the export reads);
- averaged over mirrors and folds;
- with the feature ring, passed through the detached output layer in fp32. Where nnU-Net's Triton kernels
  run, this uses their `head_apply`; otherwise it is a matmul with autocast off.

The segmentation, and the kernels that compute it, are the same with and without a sink. The fused
Triton emit still runs. The probability writer is a different hook, on the image grid, and it turns
that kernel off. The sink adds this work per source slice:

- one division by the weight sum;
- the head, with the feature ring;
- rankfield's encode, on the predictor's device.

Only the compact planes cross to the host: 13 bytes a voxel at depth 6, against 4 bytes per class
for fp32 logits. Model-grid slices are usually fewer than image-grid planes.

`rankfield.Encoder` encodes a slab as soon as the plane after it has arrived. The shell rule
reads the neighbors' winners, so that plane's argmax is all it needs from the next slab. The
result is byte for byte `rankfield.encode` on the whole volume, meta included
(`tests/test_stream.py`).

## Not yet measured

- Timings on CUDA: the cost of the sink beside the fused kernels on a real model. Everything here was
  run on CPU, plus Metal for rankfield's own tests.
- On CUDA, rankfield's encode selects classes with torch's topk and sort. Metal has a fused kernel for
  that step (`backends/metal_encode.py`); CUDA does not yet.
