"""What source_plane_sink costs nnU-Net's streaming predictor: one case, one model, three GPU passes.

The case is preprocessed once; the predictor's GPU pass (_predict_case: sliding window, ring, emit, export geometry)
is then timed, after a warm-up pass with the sink (which compiles every kernel; its time is reported as
first_rankfield_s), for
  none      no sink: the predictor as shipped;
  null      a sink that does nothing: the hook's own work per source slice (the division by the weight sum, the
            output layer with the feature ring) and nothing else;
  rankfield RankfieldSink: that plus rankfield.Encoder on the predictor's device and the compact planes to the host.
With --classic it also times the classic route on the same case (classic(): the whole logit volume, nnU-Net's CPU
export, rankfield.encode), which the rankfield pass replaces. Each pass reports its wall time (device synchronized), peak device memory, and whether its segmentation is the
no-sink one. Runs anywhere nnU-Net does (device cpu for a smoke test); bench_modal.py runs it on a GPU.

    python bench_sink.py MODEL_FOLDER CASE.nii.gz [--device cuda] [--depth 6]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from rankfield_sink import RankfieldSink, encode_nnunet


class NullSink:
    def begin(self, slab_axis, source_shape, properties):
        pass

    def put(self, i, logits):
        pass

    def finish(self):
        pass

    def abort(self):
        pass


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def classic(model_folder: str, data: np.ndarray, props: dict, dev: torch.device, depth: int, folds,
            checkpoint: str, streamed_segmentation: np.ndarray, export: bool = True) -> dict:
    """The classic route on the same preprocessed case: nnU-Net's original predictor builds the whole
    (K, *model grid) logit volume and returns it on the host (predict_logits_from_preprocessed_data);
    its export resamples that to the image grid on the CPU and takes the argmax
    (convert_predicted_logits_to_segmentation_with_correct_shape); rankfield encodes the logits on the
    device (copied back) and places the field (encode_nnunet). Each stage timed once, after a warm-up
    of the first two. export=False skips the CPU export (for models whose resampled logits do not fit in host
    memory); classic_s is then the GPU stages only."""
    from nnunetv2.inference.export_prediction import convert_predicted_logits_to_segmentation_with_correct_shape
    from nnunetv2.inference.predict_streaming import nnUNetPredictorStreaming

    # a second predictor, its output layer attached (feature_ring=False) and not compiled: its
    # predict_logits_from_preprocessed_data is nnUNetPredictor's own, the streaming class only checks the head
    c = nnUNetPredictorStreaming(device=dev, allow_tqdm=False, quiet=True, feature_ring=False, compile=False)
    c.initialize_from_folder_base_trainer(model_folder, list(folds), checkpoint)
    x = torch.from_numpy(data)
    out = {}

    def logits_then_field():
        _sync(dev)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        lg = c.predict_logits_from_preprocessed_data(x)
        _sync(dev)
        t1 = time.perf_counter()
        f = encode_nnunet(lg.to(dev), c.plans_manager, c.configuration_manager, c.label_manager, props,
                          depth=depth)
        _sync(dev)
        t2 = time.perf_counter()
        peak = torch.cuda.max_memory_allocated(dev) / 2 ** 30 if dev.type == "cuda" else None
        return lg, f, t1 - t0, t2 - t1, peak

    logits_then_field()                                             # warm-up
    lg, f, out["classic_logits_s"], out["classic_encode_s"], out["classic_peak_gib"] = logits_then_field()
    out["classic_logits_dtype"] = str(lg.dtype)
    out["classic_field_mb"] = f.nbytes / 1e6
    out["classic_s"] = out["classic_logits_s"] + out["classic_encode_s"]
    if export:
        t0 = time.perf_counter()
        seg = convert_predicted_logits_to_segmentation_with_correct_shape(
            lg, c.plans_manager, c.configuration_manager, c.label_manager, props)
        out["classic_segmentation_s"] = time.perf_counter() - t0
        out["classic_s"] += out["classic_segmentation_s"]
        out["classic_vs_streamed_segmentation_agreement"] = float(np.mean(seg == streamed_segmentation))
        del seg
    del lg, f                               # c goes with this frame (the closure holds it)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out


def measure(model_folder: str, case_files, device: str = "cuda", depth: int = 6, folds=(0,),
            checkpoint: str = "checkpoint_final.pth", ring_dtype=torch.half, with_classic: bool = False,
            classic_export: bool = True) -> dict:
    from nnunetv2.inference.predict_streaming import nnUNetPredictorStreaming

    dev = torch.device(device)
    p = nnUNetPredictorStreaming(device=dev, allow_tqdm=False, quiet=True)
    p.initialize_from_folder_base_trainer(model_folder, list(folds), checkpoint)
    p._prepare_standalone_inference(num_cases=1)
    p.warm_up(ring_dtype)
    t = time.perf_counter()
    data, props, _ = p._load_and_preprocess_single_case(None, list(case_files))
    out = {"preprocess_s": time.perf_counter() - t,
           "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else str(dev),
           "torch": str(torch.__version__), "classes": int(p.label_manager.num_segmentation_heads),
           "regions": bool(p.label_manager.has_regions), "model_grid": [int(n) for n in data.shape[1:]],
           "image_grid": [int(n) for n in props["shape_before_cropping"]],
           "spacing": [float(s) for s in props["spacing"]],
           "feature_ring": str(p.feature_ring_status),
           "triton_kernels": p._streaming_kernels(ring_dtype) is not None, "ring_dtype": str(ring_dtype)}
    x = torch.from_numpy(data)

    def run(sink):
        p.source_plane_sink = sink
        _sync(dev)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        seg = p._predict_case(x, props, None, ring_dtype)
        _sync(dev)
        dt = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated(dev) / 2 ** 30 if dev.type == "cuda" else None
        p.source_plane_sink = None
        return seg, dt, peak

    # warm-up, with the sink: first-pass allocations, cuDNN plans, and every kernel either path
    # compiles (nnU-Net's streaming kernels, rankfield's Triton select kernel); reported, not compared
    _, out["first_rankfield_s"], _ = run(RankfieldSink(p, depth=depth))
    ref, out["none_s"], out["none_peak_gib"] = run(None)
    seg, out["null_s"], out["null_peak_gib"] = run(NullSink())
    out["null_same_segmentation"] = bool(np.array_equal(seg, ref))
    sink = RankfieldSink(p, depth=depth)
    seg, out["rankfield_s"], out["rankfield_peak_gib"] = run(sink)
    out["rankfield_same_segmentation"] = bool(np.array_equal(seg, ref))
    f = sink.last
    voxels = int(np.prod(out["model_grid"]))
    out.update(depth=int(f.meta["depth"]), field_mb=f.nbytes / 1e6,
               fp16_logits_mb=2 * out["classes"] * voxels / 1e6)
    if with_classic:
        del sink
        out.update(classic(model_folder, data, props, dev, depth, folds, checkpoint, ref, classic_export))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_folder")
    ap.add_argument("case", nargs="+")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--checkpoint", default="checkpoint_final.pth")
    ap.add_argument("--classic", action="store_true", help="also time the classic route (see classic())")
    ap.add_argument("--no-classic-export", action="store_true", help="the classic route without its CPU export")
    a = ap.parse_args()
    print(json.dumps(measure(a.model_folder, a.case, a.device, a.depth, checkpoint=a.checkpoint,
                             with_classic=a.classic, classic_export=not a.no_classic_export), indent=1))


if __name__ == "__main__":
    main()
