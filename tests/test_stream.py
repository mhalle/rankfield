"""The streaming encoders store exactly what encode and encode_regions store on the whole volume.

``Encoder`` and ``RegionEncoder`` take the logits in z order, a plane or a block at a time, as a
predictor that never holds the volume hands them over (nnU-Net's streaming inference). Here the
same fields are fed plane by plane and in uneven blocks, with slabs from one plane up, and the
planes AND the meta are compared with ``encode`` on the whole volume: the meta too, because the
measured maxima of the tails are taken before quantizing and a per-slab shortcut would round them.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

import rankfield as rf
from conftest import devices, logits


def ties(K, shape=(7, 6, 9), seed=0, top=3):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, top, (K, *shape), generator=g).float()


FIELDS = {
    "blobby": lambda K: logits(K=K, shape=(9, 7, 8), seed=K, noise=0.4),
    "blobby fp16": lambda K: logits(K=K, shape=(9, 7, 8), seed=K + 1, noise=0.4).half(),
    "ties": lambda K: ties(K, seed=K),
}
SETTINGS = [dict(), dict(depth=3), dict(depth=1), dict(keep="clip"), dict(keep="shell"),
            dict(tail_temperatures=(1.0, 4.0)), dict(tail_temperatures=(2.0,)), dict(with_tail=False)]


def _arrays(code):
    out = {"support": code.support}
    for name in ("ranks", "tail"):
        if getattr(code, name) is not None:
            out[name] = getattr(code, name)
    for t, a in (code.tails or {}).items():
        out[f"tail@{t}"] = a
    return out


def _same(a, b, what):
    ea, eb = _arrays(a), _arrays(b)
    assert ea.keys() == eb.keys(), what
    for k in ea:
        assert ea[k].dtype == eb[k].dtype, f"{what}: {k}"
        np.testing.assert_array_equal(ea[k], eb[k], err_msg=f"{what}: {k}")
    assert a.meta == b.meta, what


def _feed(enc, lg, sizes):
    """Put lg's planes in blocks of the given sizes, cycling; a size of 0 puts a single (K, Y, X) plane."""
    z, i = 0, 0
    while z < lg.shape[1]:
        n = sizes[i % len(sizes)]
        if n == 0:
            enc.put(lg[:, z])
            z += 1
        else:
            enc.put(lg[:, z:z + n])
            z += n
        i += 1
    return enc.close()


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("K", [2, 5, 12])
@pytest.mark.parametrize("kw", SETTINGS, ids=lambda kw: ",".join(f"{k}={v}" for k, v in kw.items()) or "default")
def test_a_stream_of_planes_stores_what_encode_stores(dev, field, K, kw):
    lg = FIELDS[field](K).to(dev)
    whole = rf.encode(lg, **kw)
    for slab in (1, 2, 4, 64):
        for sizes in ([0], [3, 1, 0, 2]):
            for planes in (None, int(lg.shape[1])):
                got = _feed(rf.Encoder(slab=slab, planes=planes, **kw), lg, sizes)
                _same(got, whole, f"{dev} {field} K={K} {kw} slab={slab} sizes={sizes} planes={planes}")


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("K", [1, 4, 9])
def test_a_stream_of_region_planes_stores_what_encode_regions_stores(dev, K):
    lg = logits(K=K, shape=(9, 7, 8), seed=K, noise=0.4).to(dev)
    for kw in (dict(), dict(threshold=0.5, clip=4.0)):
        whole = rf.encode_regions(lg, **kw)
        for slab in (1, 3, 64):
            for sizes in ([0], [2, 0, 5]):
                got = _feed(rf.RegionEncoder(slab=slab, **kw), lg, sizes)
                _same(got, whole, f"{dev} K={K} {kw} slab={slab} sizes={sizes}")


def test_the_slab_is_sized_by_the_budget_as_encode_sizes_it():
    lg = logits(K=20, shape=(12, 16, 16), seed=3)
    enc = rf.Encoder(memory_budget=2_000_000, planes=12)
    enc.put(lg[:, 0])
    assert enc.slab == rf.choose_slab((12, 16, 16), 20, rf.DEFAULT_DEPTH, 1, 2_000_000)
    for z in range(1, 12):
        enc.put(lg[:, z])
    _same(enc.close(), rf.encode(lg, memory_budget=2_000_000), "budget")


def test_a_plane_is_released_once_its_slab_is_encoded():
    """The encoder holds a reference to what was put, not a copy, and only until the plane is
    encoded - a slab and one plane later. A plane written over after that changes nothing, so a
    producer may reuse its buffer on that schedule."""
    lg = logits(K=6, shape=(10, 7, 8), seed=5, noise=0.4)
    whole = rf.encode(lg, depth=3)
    planes = [lg[:, z].clone() for z in range(lg.shape[1])]
    enc = rf.Encoder(depth=3, slab=2)
    for z, p in enumerate(planes):
        enc.put(p)
        if z >= 3:
            planes[z - 3].fill_(1e4)          # encoded by now: slab 2, plus the one plane after
    _same(enc.close(), whole, "planes overwritten after their slab")


def test_only_the_neighboring_planes_winners_are_read():
    """A slab's edge looks one plane past it for the shell rule, and only at that plane's winners:
    logits that keep every winner and move every gap change the halo's gaps, not the slab's."""
    lg = logits(K=6, shape=(6, 7, 8), seed=9, noise=0.4)
    a, b = rf.Encoder(depth=3, slab=3), rf.Encoder(depth=3, slab=3)
    for z in range(3):
        a.put(lg[:, z])
        b.put(lg[:, z])
    nxt = lg[:, 3]
    a.put(nxt)
    b.put(nxt + torch.randn_like(nxt) * 0.01 + (nxt == nxt.max(0, keepdim=True).values) * 5.0)
    assert a._z == b._z == 3                  # the first slab is encoded, with the next plane as halo
    for name in ("_ranks", "_support", "_tail"):
        np.testing.assert_array_equal(getattr(a, name).parts[0], getattr(b, name).parts[0])


class TestRefusals:
    def test_a_plane_of_another_shape_is_refused(self):
        enc = rf.Encoder()
        enc.put(torch.zeros(4, 5, 6))
        with pytest.raises(ValueError, match="every plane"):
            enc.put(torch.zeros(4, 5, 7))
        with pytest.raises(ValueError, match="every plane"):
            enc.put(torch.zeros(3, 5, 6))

    def test_input_that_is_not_logits_is_refused(self):
        with pytest.raises(TypeError):
            rf.Encoder().put(np.zeros((4, 5, 6), np.float32))
        with pytest.raises(TypeError):
            rf.Encoder().put(torch.zeros(4, 5, 6, dtype=torch.int64))
        with pytest.raises(ValueError):
            rf.Encoder().put(torch.zeros(4, 5))

    def test_the_announced_plane_count_is_held_to(self):
        enc = rf.Encoder(planes=2)
        enc.put(torch.zeros(4, 2, 5, 6))
        with pytest.raises(ValueError, match="more planes"):
            enc.put(torch.zeros(4, 5, 6))
        short = rf.RegionEncoder(planes=3)
        short.put(torch.zeros(4, 5, 6))
        with pytest.raises(ValueError, match="1 planes put of the 3"):
            short.close()

    def test_closing_twice_or_putting_after_close_is_refused(self):
        enc = rf.Encoder()
        enc.put(torch.zeros(4, 5, 6))
        enc.close()
        with pytest.raises(RuntimeError):
            enc.close()
        with pytest.raises(RuntimeError):
            enc.put(torch.zeros(4, 5, 6))

    def test_closing_with_nothing_put_is_refused(self):
        with pytest.raises(ValueError, match="no logits"):
            rf.Encoder().close()

    @pytest.mark.parametrize("bad", [dict(slab=0), dict(memory_budget=0), dict(planes=-1),
                                     dict(keep="nearest"), dict(tail_temperatures=(0.0,))])
    def test_a_bad_setting_is_refused_before_any_plane(self, bad):
        with pytest.raises(ValueError):
            rf.Encoder(**bad)
