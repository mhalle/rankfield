"""What source_plane_sink costs a batch: nnU-Net's predict_cases_streaming, with and without RankfieldSink.

In a batch the predictor overlaps three stages: preprocessing in a pool of worker processes, the GPU pass in this
process, and export (nnU-Net's writer) in another pool. The sink adds to the GPU pass only, so what it costs a batch
depends on which stage is the bottleneck. Per model this runs:
  warm-up   two cases with the sink (pools started, every kernel compiled; not reported);
  none      the batch without a sink;
  rankfield the same batch with RankfieldSink. Each field is counted and dropped: writing it is not measured.
and reports each batch's wall time, the summed GPU-pass time, and the per-case stage timings nnU-Net records.

    python bench_batch.py MODEL_FOLDER OUT_DIR CASE.nii.gz [CASE.nii.gz ...] [--repeat 2] [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from rankfield_sink import RankfieldSink


def measure_batch(model_folder: str, case_paths, out_dir: str, device: str = "cuda", repeat: int = 2,
                  depth: int = 6, folds=(0,), checkpoint: str = "checkpoint_final.pth",
                  num_processes_preprocessing: int = 3, num_processes_export: int = 3) -> dict:
    from nnunetv2.inference.predict_streaming import nnUNetPredictorStreaming

    dev = torch.device(device)
    cases = [[p] for p in case_paths] * repeat
    names = [f"{os.path.basename(p).split('.')[0]}_{i}" for i, p in enumerate(list(case_paths) * repeat)]
    os.makedirs(out_dir, exist_ok=True)
    out = {"device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else str(dev),
           "cases": len(cases), "cpus": os.cpu_count(),
           "num_processes_preprocessing": num_processes_preprocessing, "num_processes_export": num_processes_export}
    with nnUNetPredictorStreaming(device=dev, allow_tqdm=False, quiet=True,
                                  num_processes_preprocessing=num_processes_preprocessing,
                                  num_processes_export=num_processes_export) as p:
        p.initialize_from_folder_base_trainer(model_folder, list(folds), checkpoint)
        out["classes"] = int(p.label_manager.num_segmentation_heads)
        fields = {"n": 0, "mb": 0.0}

        def keep_count(field, properties):
            fields["n"] += 1
            fields["mb"] += field.nbytes / 1e6

        def batch(sink, cs, ns):
            p.source_plane_sink = sink
            t = time.perf_counter()
            p.predict_cases_streaming(cs, None, [os.path.join(out_dir, n) for n in ns])
            wall = time.perf_counter() - t
            p.source_plane_sink = None
            tm = p.last_case_timings
            return {"wall_s": wall, "gpu_s": sum(x.get("predict", 0.0) for x in tm),
                    "preprocess_s": sum(x.get("load_and_preprocess", 0.0) for x in tm),
                    "export_s": sum(x.get("export", 0.0) for x in tm),
                    "predict_per_case_s": [round(x.get("predict", 0.0), 3) for x in tm]}

        batch(RankfieldSink(p, depth=depth, on_field=keep_count), cases[:2], names[:2])        # warm-up
        fields.update(n=0, mb=0.0)
        out["none"] = batch(None, cases, names)
        out["rankfield"] = batch(RankfieldSink(p, depth=depth, on_field=keep_count), cases, names)
        out["rankfield"].update(fields=fields["n"], fields_mb=round(fields["mb"], 1))
    out["wall_added_s"] = out["rankfield"]["wall_s"] - out["none"]["wall_s"]
    out["gpu_added_s"] = out["rankfield"]["gpu_s"] - out["none"]["gpu_s"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_folder")
    ap.add_argument("out_dir")
    ap.add_argument("case", nargs="+")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--checkpoint", default="checkpoint_final.pth")
    a = ap.parse_args()
    print(json.dumps(measure_batch(a.model_folder, a.case, a.out_dir, a.device, a.repeat, a.depth,
                                   checkpoint=a.checkpoint), indent=1))


if __name__ == "__main__":
    main()
