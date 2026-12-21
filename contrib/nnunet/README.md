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

## Measured on a GPU

On 2026-12-21, `bench_modal.py` ran `bench_sink.py` on a Modal A10 (torch 2.16, CUDA 13.2, Triton
3.9), using nnU-Net `8a222aa` with this patch and TotalSegmentator's models. The case was a clinical
torso CT, 709 x 768 x 768 at 1.0 x 0.65 x 0.65 mm.

Each figure is the GPU pass (`_predict_case`), timed once. Before the timed passes, one untimed
pass ran with the sink attached, so every kernel was already compiled. Run-to-run noise is not
known. nnU-Net's fused Triton kernels were on in every pass, and the segmentation was identical to
the no-sink pass in every case.

| Model, K | Model grid | Ring | No sink | Null sink | RankfieldSink, depth 6 |
|---|---|---|---|---|---|
| organs, 25 | 473 x 333 x 333 | logits | 9.09 s, 2.35 GiB | 9.12 s (+0.3 %) | 10.22 s (+12 %), 2.46 GiB |
| total, 118 | 236 x 167 x 167 | features | 1.41 s, 1.41 GiB | 1.43 s (+1 %) | 1.79 s (+26 %), 1.54 GiB |

- **The hook alone (null sink) costs almost nothing.** With the logit ring, that is the division
  by the weight sum. With the feature ring, it is also the output layer on every source slice.
- **The rest is rankfield's encode:** 1.1 s and 0.36 s.
  - The select step runs as one Triton kernel (`rankfield/backends/triton_encode.py`).
  - Before that kernel, on torch's topk and sort, the sink added 2.8 s (+32 %) and 1.0 s (+71 %).
  - What remains is torch work: the gaps, the tail's partition function (a sum over the classes,
    in class order), the gap byte, and the copy to the host.
- **Compiling the kernels is a one-time cost** per process, and Triton caches the result on disk.
  - The first pass with the sink took 14.3 s for organs, against 10.2 s once warm. That includes
    compiling rankfield's select kernel.
  - For total it took 4.3 s, against 1.8 s, mostly nnU-Net's `head_apply` and the other network.
  - An earlier run of this benchmark warmed up without the sink, so it counted those compiles as
    sink cost. That made the hook look like +17 %.
- **Memory:** peak device memory rose by 0.11 and 0.13 GiB.
- **Host traffic:** what reaches the host is the field, 682 MB and 86 MB, against 2.6 GB and 1.6 GB
  of fp16 logits.

### In a batch

`bench_modal.py --batch` runs `bench_batch.py`, which sends eight cases through
`predict_cases_streaming`: four clinical CTs from `labelfield-bench`, each twice. nnU-Net overlaps
three stages here:

- preprocessing, in 3 worker processes;
- the GPU pass, in the main process;
- export with nnU-Net's writer, in 3 more workers.

Each model first ran a two-case batch with the sink, to start the pools and compile the kernels.
At eight cases nnU-Net also compiles the network, and the times below include that. The sink
counted each field and dropped it, so writing the fields is not measured. The run used an A10 and
8 CPUs, on 2026-12-21.

| Model, K | Batch wall time, no sink | With RankfieldSink | GPU passes, summed | Preprocessing, summed over workers |
|---|---|---|---|---|
| organs, 25 | 65.4 s | 63.6 s | 22.2 s, then 27.3 s with the sink | 152 s |
| total, 118 | 50.1 s | 48.2 s | 7.8 s, then 8.4 s with the sink | 128 s |

- **Preprocessing is the bottleneck.** The GPU worked for a third of the batch or less.
- **The sink's GPU time is hidden.** It adds 5.0 s and 0.6 s of GPU time over eight cases, and the
  batch does not take longer. The 2 s it finished sooner is within what one run can tell apart.
- **A faster CPU stage would expose the sink's cost.** With more preprocessing workers, or with
  cases preprocessed ahead of time, the GPU becomes the limit. The sink would then cost about
  what the single-case table above shows.
- **The fields total 2.7 GB and 0.34 GB for the eight cases.** They reach the host as the GPU
  pass finishes.

### Against the classic route

`bench_modal.py --classic` also times the classic route on the same preprocessed case:

1. nnU-Net's original predictor builds the whole logit volume and returns it to the host
   (`predict_logits_from_preprocessed_data`).
2. Its export resamples the logits to the image grid on the CPU and takes the argmax
   (`convert_predicted_logits_to_segmentation_with_correct_shape`).
3. rankfield encodes the logits on the GPU (`encode_nnunet`).

The case was the torso CT on an A10 with 8 CPUs, on 2026-12-21, using the organs model (K=25):

| Route | GPU logits and segmentation | rankfield encode | CPU export | Total | Peak device memory |
|---|---|---|---|---|---|
| streaming, with RankfieldSink | 10.2 s (one pass) | in the pass | none | 10.2 s | 2.46 GiB |
| classic | 9.7 s (logits only) | 1.4 s | 508.5 s | 519.6 s | 6.74 GiB |

- **Streaming with the sink is faster even without the CPU export:** 10.2 s against 11.0 s.
- **The classic CPU export dominates.** It took 8.5 minutes. In a classic batch it runs in export
  workers, alongside the next cases, but it remains the slowest stage.
- **Both routes produce the same field size,** 682 MB.
- **The two segmentations agree on 99.998 % of voxels.** The classic route accumulates in fp16 and
  resamples on the CPU; the streaming predictor resamples on the GPU.

The total model (K=118) could not run the classic export. That step resamples 118 classes of fp16
logits to 709 x 768 x 768, which is about 99 GB before working copies. A first run hit Modal's
40-minute timeout during it, with 64 GB of memory. A second run (`--no-classic-export --model
total`) timed only the classic route's GPU stages:

| Route | GPU work | rankfield encode | Total | Peak device memory |
|---|---|---|---|---|
| streaming, with RankfieldSink | 1.76 s (one pass, segmentation included) | in the pass | 1.76 s | 1.54 GiB |
| classic, without its export | 1.24 s (logits only) | 0.48 s | 1.72 s | 4.14 GiB |

- **The two routes tie on GPU time.** Each figure is from one run, and they differ by 0.04 s.
- **The classic route is not finished at that point.** It still has no segmentation, and the step
  that makes one needs about 99 GB of host memory.
- **The streaming pass needs a little over a third of the device memory.**
- **Both fields are 86 MB.**
