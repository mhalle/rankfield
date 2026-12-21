"""RankfieldSink on nnU-Net's streaming predictor, end to end (needs nnU-Net with the source_plane_sink hook).

- the field the sink streams is byte for byte, meta and placement included, encode_nnunet on the logits the predictor
  handed over, for every slab axis, the logit and the feature ring, fp32 and fp16 rings, and a region model;
- restored onto "input" it gives nnU-Net's own segmentation but at near-ties (the placement is exact);
- a failed case leaves no field behind.
CPU, with the tiny models of nnU-Net's own streaming tests.
"""
import tempfile

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ps = pytest.importorskip("nnunetv2.inference.predict_streaming")
if not hasattr(ps.nnUNetPredictorStreaming, "source_plane_sink"):
    pytest.skip("this nnU-Net has no source_plane_sink (source_plane_sink.patch)", allow_module_level=True)

import rankfield as rf  # noqa: E402
from nnunetv2.inference.streaming_pipeline import load_npy_case  # noqa: E402
from nnunetv2.tests.test_predict_streaming_batch import _image, write_model_folder  # noqa: E402
from nnunetv2.tests.test_predict_streaming_feature_ring import _case, _predictor  # noqa: E402

from rankfield_sink import RankfieldSink, encode_nnunet  # noqa: E402

CPU = torch.device("cpu")


class Tee:
    """Hands every call to each sink; also keeps the planes, so the volume can be encoded whole."""

    def __init__(self, sink):
        self.sink = sink

    def begin(self, a, shape, props):
        self.a, self.planes = a, []
        self.sink.begin(a, shape, props)

    def put(self, i, x):
        self.planes.append(x.detach().clone())
        self.sink.put(i, x)

    def finish(self):
        self.sink.finish()

    def abort(self):
        self.sink.abort()

    def volume(self):
        perm = [self.a] + [ax for ax in range(3) if ax != self.a]
        return torch.stack(self.planes, 1).permute(0, *[1 + int(i) for i in np.argsort(perm)]).contiguous()


def _arrays(code):
    out = {"support": code.support}
    for name in ("ranks", "tail"):
        if getattr(code, name) is not None:
            out[name] = getattr(code, name)
    return out


def _same(a, b, what):
    ea, eb = _arrays(a), _arrays(b)
    assert ea.keys() == eb.keys(), what
    for k in ea:
        np.testing.assert_array_equal(ea[k], eb[k], err_msg=f"{what}: {k}")
    assert a.meta == b.meta, what
    assert a.labels == b.labels and a.frame == b.frame and a.geometry == b.geometry, what


@pytest.fixture(scope="module")
def model_folder():
    with tempfile.TemporaryDirectory() as tmp:
        write_model_folder(tmp)
        yield tmp


@pytest.mark.parametrize("slab_axis", [0, 1, 2])
@pytest.mark.parametrize("feature_ring", [False, True])
@pytest.mark.parametrize("ring_dtype", ["float32", "float16"])
def test_the_streamed_field_is_encode_nnunet_on_the_handed_logits(model_folder, slab_axis, feature_ring, ring_dtype):
    img, props = _image(1, (36, 30, 33)), {"spacing": [1.3, 0.8, 1.0]}
    p = ps.nnUNetPredictorStreaming(tile_step_size=0.5, use_gaussian=True, use_mirroring=False, device=CPU,
                                    allow_tqdm=False, quiet=True, compile=False, feature_ring=feature_ring)
    p.initialize_from_folder_base_trainer(model_folder, [0])
    sink = RankfieldSink(p, depth=4, slab=3)
    p.source_plane_sink = tee = Tee(sink)
    seg = p.predict_single_case_streaming((img, props), load_npy_case, None, slab_axis=slab_axis,
                                          ring_dtype=getattr(torch, ring_dtype))
    field, case = sink.last, sink.last_properties
    whole = encode_nnunet(tee.volume(), p.plans_manager, p.configuration_manager, p.label_manager, case, depth=4)
    _same(field, whole, f"axis {slab_axis} feature_ring={feature_ring} {ring_dtype}")
    assert len(np.unique(seg)) > 3


def test_restored_onto_the_input_it_is_nnunets_segmentation_but_at_near_ties(model_folder):
    """Placement: with every class kept (depth >= K), a restored label can differ from nnU-Net's only where its top
    two trilinear logits are within the gap byte's quantum; a misplaced field would differ where they are far apart.
    This toy model's logits are rough (-80 to 29 over a few voxels), so near-ties are common: 0.11 % of voxels here,
    against 0.001 % to 0.009 % on TotalSegmentator's (docs/nnunet.md)."""
    img, props = _image(1, (36, 30, 33)), {"spacing": [1.3, 0.8, 1.0]}
    p = ps.nnUNetPredictorStreaming(tile_step_size=0.5, use_gaussian=True, use_mirroring=False, device=CPU,
                                    allow_tqdm=False, quiet=True, compile=False)
    p.initialize_from_folder_base_trainer(model_folder, [0])
    sink = RankfieldSink(p, depth=6)
    p.source_plane_sink = tee = Tee(sink)
    seg = p.predict_single_case_streaming((img, props), load_npy_case, None, slab_axis=1)
    assert sink.last.meta["exhaustive"]
    case = sink.last_properties
    trilinear = torch.nn.functional.interpolate(tee.volume().float()[None], mode="trilinear", align_corners=False,
                                                size=case["shape_after_cropping_and_before_resampling"])[0]
    assert np.array_equal(trilinear.argmax(0).numpy(), seg)        # what nnU-Net's streaming export computes
    labels = np.transpose(rf.restore([rf.Part(field=sink.last)], grid="input").labels,
                          p.plans_manager.transpose_backward)
    top2 = trilinear.topk(2, 0).values
    gap = (top2[0] - top2[1]).numpy()
    differ = labels != seg
    assert float(differ.mean()) < 0.002
    assert float(gap[differ].max()) < 0.05


def test_a_region_model(model_folder):
    data, props = _case((30, 27, 21), (37, 25, 26))
    p = _predictor(CPU, regions=[1, 2, 3], num_classes=3)
    sink = RankfieldSink(p)
    p.source_plane_sink = tee = Tee(sink)
    p._prepare_standalone_inference()
    seg = p._predict_and_export_streaming(data, props, ring_dtype=torch.float32)
    whole = encode_nnunet(tee.volume(), p.plans_manager, p.configuration_manager, p.label_manager, props)
    assert sink.last.meta["mode"] == "regions"
    _same(sink.last, whole, "regions")         # (rankfield's restore does not take region fields yet)
    assert seg.shape == tuple(props["shape_before_cropping"])


def test_a_failed_case_leaves_no_field(model_folder):
    data, props = _case((30, 27, 21), (37, 25, 26))
    p = _predictor(CPU)
    seen = []
    sink = RankfieldSink(p, on_field=lambda f, pr: seen.append(f))
    orig = sink.put

    def put(i, x):
        if i == 5:
            raise RuntimeError("the device went away")
        orig(i, x)
    sink.put = put
    p.source_plane_sink = sink
    p._prepare_standalone_inference()
    with pytest.raises(RuntimeError, match="went away"):
        p._predict_and_export_streaming(data, props, ring_dtype=torch.float32)
    assert sink.last is None and seen == [] and sink._enc is None
