"""bench_sink.py on a Modal GPU, with TotalSegmentator's models and a clinical CT from the labelfield-bench Volume.

The image installs nnU-Net at the commit source_plane_sink.patch is made against, with the patch applied as shipped;
rankfield's working tree and this folder are attached at run time. One run: two models (organs, 25 classes at 1.5 mm;
total, 118 classes at 3 mm) on one CT, four GPU passes each - a few minutes of an A10G.

    uv run --no-project --with modal modal run contrib/nnunet/bench_modal.py [--case torso]
    uv run --no-project --with modal modal run contrib/nnunet/bench_modal.py --batch [--repeat 2]

--classic also times the classic route on the case (bench_sink.classic: the whole logit volume, nnU-Net's CPU
export, rankfield.encode); --no-classic-export leaves out that CPU export (the total model's resampled logits
need ~99 GB), and --model organs|total runs one model. --batch runs bench_batch.py instead: the four CTs, each twice, through predict_cases_streaming (8 CPUs for its
preprocessing and export workers).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
NNUNET_COMMIT = "8a222aa"
RESULTS = "/bench/totalseg/nnunet/results"
MODELS = {
    "organs": f"{RESULTS}/Dataset831_TotalSegmentator_part1_organs_1830subj/nnUNetTrainerNoMirroring__nnUNetPlans__3d_fullres",
    "total": f"{RESULTS}/Dataset836_TotalSegmentator_total_3mm_1559subj/"
             "nnUNetTrainer_4000epochs_NoMirroring__nnUNetPlans__3d_fullres",
}


def _labelfield_spec() -> str:
    m = re.search(r'"(labelfield @ git\+[^"]+)"', (ROOT / "pyproject.toml").read_text())
    if not m:
        raise SystemExit("pyproject.toml: no labelfield git dependency found")
    return m.group(1)


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch>=2.7", "triton>=3.0", "numpy>=1.24",
                 _labelfield_spec() if modal.is_local() else "labelfield")
    .run_commands(f"git clone -q https://github.com/MIC-DKFZ/nnUNet.git /opt/nnUNet && "
                  f"git -C /opt/nnUNet checkout -q {NNUNET_COMMIT}")
    .add_local_file(str(HERE / "source_plane_sink.patch"), "/opt/source_plane_sink.patch", copy=True)
    .run_commands("git -C /opt/nnUNet apply /opt/source_plane_sink.patch && pip install -q -e /opt/nnUNet")
    .add_local_dir(str(ROOT / "src" / "rankfield"), remote_path="/root/pkg/rankfield")
    .add_local_dir(str(HERE), remote_path="/root/contrib", ignore=["__pycache__", "*.patch"])
)

app = modal.App("rankfield-nnunet-sink-bench", image=image)
bench = modal.Volume.from_name("labelfield-bench")


# memory: the classic route's CPU export resamples the whole fp16 logit volume to the image grid (25 classes of a
# 709 x 768 x 768 CT: 21 GB, plus its working copies)
@app.function(gpu="A10G", cpu=8, memory=65536, timeout=2400, volumes={"/bench": bench})
def run(case: str, depth: int, classic: bool = False, classic_export: bool = True, model: str = "") -> list:
    import sys
    sys.path[:0] = ["/root/pkg", "/root/contrib"]
    import os
    os.environ.setdefault("nnUNet_results", RESULTS)
    from bench_sink import measure
    out = []
    for name, folder in MODELS.items():
        if model and name != model:
            continue
        r = measure(folder, [f"/bench/cases/{case}.nii.gz"], "cuda", depth, with_classic=classic,
                    classic_export=classic_export)
        r["model"] = name
        out.append(r)
        print(json.dumps(r), flush=True)
    return out


CASES = ["torso", "cap", "chest", "abdomen"]


@app.function(gpu="A10G", cpu=8, memory=32768, timeout=1800, volumes={"/bench": bench})
def run_batch(repeat: int, depth: int) -> list:
    """bench_batch.py: the four CTs, each `repeat` times, through predict_cases_streaming."""
    import sys
    sys.path[:0] = ["/root/pkg", "/root/contrib"]
    import os
    os.environ.setdefault("nnUNet_results", RESULTS)
    from bench_batch import measure_batch
    out = []
    for name, folder in MODELS.items():
        r = measure_batch(folder, [f"/bench/cases/{c}.nii.gz" for c in CASES], f"/tmp/out/{name}", "cuda",
                          repeat, depth)
        r["model"] = name
        out.append(r)
        print(json.dumps(r), flush=True)
    return out


@app.local_entrypoint()
def main(case: str = "torso", depth: int = 6, batch: bool = False, repeat: int = 2, classic: bool = False,
         no_classic_export: bool = False, model: str = ""):
    results = run_batch.remote(repeat, depth) if batch else run.remote(case, depth, classic, not no_classic_export,
                                                                         model)
    for r in results:
        print(json.dumps(r, indent=1))
