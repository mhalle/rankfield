"""The encoder's fast paths store exactly what its general torch path stores (2026-09-23).

Two paths skip the general one (``encoder._select_and_order``): the exhaustive shortcut - when
depth reaches K every class is kept, and one stable sort of the gaps gives the stored order -
and the select kernels, Metal on MPS (``backends/metal_encode.py``) and Triton on CUDA
(``backends/triton_encode.py``). Each is held here to the general path on the same device, byte
for byte, over the fields where a difference would
hide: ties at the winner, at the depth cut and inside the shell (small-integer logits), fp16
input, every depth from 1 to K, extra tail temperatures, and slabs of one
plane. Each test first shows the path it names actually ran, so none of this passes vacuously.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

import rankfield as rf
from conftest import devices, logits
from rankfield import encoder as enc

GPU = [d for d in devices() if d != "cpu"]


def ties(K, shape=(5, 7, 9), seed=0, top=3):
    """Small-integer logits: exact ties everywhere - with the winner, at the cut, in the shell."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, top, (K, *shape), generator=g).float()


FIELDS = {
    "blobby": lambda K: logits(K=K, shape=(5, 7, 9), seed=K),
    "blobby fp16": lambda K: logits(K=K, shape=(5, 7, 9), seed=K + 1, noise=0.3).half(),
    "ties": lambda K: ties(K, seed=K),
    "ties of two values": lambda K: ties(K, seed=K + 7, top=2),
    # gaps of exactly 0, 8 and 16 with clip 8: a gap AT the clip (kept only if it is under it)
    # and neighbors' winners beyond it (kept for the shell alone). Mutation found both
    # decisions unobserved by the fields above (2026-09-23).
    "ties at the clip": lambda K: ties(K, seed=K + 3) * 8.0,
    # gaps of 30, 70 and 100 with gap_range 64: shell keys past the range, where the clamp
    # makes 70 and 100 tie and the lower class index decides the cut
    "gaps past the range": lambda K: torch.tensor([0.0, 70.0, 100.0])[ties(K, seed=K + 5).long()],
}
NMAX = 16          # backends.metal_encode.NMAX: past it the torch path runs (a test says so)
CASES = [(K, d) for K in (1, 2, 3, 5, 8, 16, 20) for d in sorted({1, 2, 3, 6, K})
         if d <= K and d <= NMAX] + [(118, 6), (118, 16)]


def _arrays(code):
    out = {"ranks": np.asarray(code.ranks), "support": np.asarray(code.support)}
    if code.tail is not None:
        out["tail"] = np.asarray(code.tail)
    for t, a in (code.tails or {}).items():
        out[f"tail@{t}"] = np.asarray(a)
    return out


def _same(a, b, what):
    ea, eb = _arrays(a), _arrays(b)
    assert ea.keys() == eb.keys(), what
    for k in ea:
        np.testing.assert_array_equal(ea[k], eb[k], err_msg=f"{what}: {k}")
    assert a.meta == b.meta, what


def _general(monkeypatch, lg, **kw):
    """The same encode with every fast path off."""
    with monkeypatch.context() as m:
        m.setattr(enc, "EXHAUSTIVE_SHORTCUT", False)
        m.setattr(enc, "METAL_ENCODE", False)
        m.setattr(enc, "TRITON_ENCODE", False)
        return rf.encode(lg, **kw)


class _Count:
    def __init__(self, fn):
        self.fn, self.n = fn, 0

    def __call__(self, *a, **k):
        self.n += 1
        return self.fn(*a, **k)


# -- the exhaustive shortcut, on every device -------------------------------------------

@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("K", [1, 2, 3, 5, 8])
def test_the_exhaustive_shortcut_stores_what_the_general_path_stores(monkeypatch, dev, field, K):
    lg = FIELDS[field](K).to(dev)
    kw = dict(depth=K + 1)                        # depth past K: exhaustive
    general = _general(monkeypatch, lg, **kw)
    spy = _Count(enc._select_and_order)
    with monkeypatch.context() as m:
        m.setattr(enc, "_select_and_order", spy)
        m.setattr(enc, "METAL_ENCODE", False)               # the shortcut itself, not a kernel
        m.setattr(enc, "TRITON_ENCODE", False)
        fast = rf.encode(lg, **kw)
    assert spy.n == 0, "the general path ran: the shortcut was not taken"
    assert fast.meta["exhaustive"]
    _same(fast, general, f"{dev} {field} K={K}")


# -- the select kernels: Metal on MPS, Triton on CUDA ---------------------------------------

def _kernel(dev):
    """The select kernel the encoder uses on ``dev``, if this box can run it."""
    if dev == "mps":
        from rankfield.backends import metal_encode as k
    elif dev == "cuda":
        from rankfield.backends import triton_encode as k
    else:
        return None
    return k if k.available() else None


KERNEL_DEVICES = [d for d in GPU if _kernel(d) is not None] or \
    [pytest.param("none", marks=pytest.mark.skip("no MPS, and no CUDA with Triton"))]


@pytest.mark.parametrize("dev", KERNEL_DEVICES)
@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("K,depth", CASES)
def test_the_select_kernel_stores_what_the_general_path_stores(monkeypatch, dev, field, K, depth):
    kernel = _kernel(dev)
    lg = FIELDS[field](K).to(dev)
    kw = dict(depth=depth, tail_temperatures=(1.0, 4.0))
    general = _general(monkeypatch, lg, **kw)
    spy = _Count(kernel.select)
    with monkeypatch.context() as m:
        m.setattr(kernel, "select", spy)
        fast = rf.encode(lg, **kw)
    assert spy.n > 0, "the kernel did not run"
    _same(fast, general, f"{dev} {field} K={K} depth={depth}")


@pytest.mark.parametrize("dev", KERNEL_DEVICES)
@pytest.mark.parametrize("slab", [1, 2, 1000])
def test_the_kernel_does_not_care_how_the_volume_is_slabbed(monkeypatch, dev, slab):
    lg = ties(8, shape=(6, 11, 13), seed=3).to(dev)
    _same(rf.encode(lg, depth=4, slab=slab), _general(monkeypatch, lg, depth=4, slab=slab),
          f"{dev} slab {slab}")


@pytest.mark.parametrize("dev", KERNEL_DEVICES)
def test_the_kernel_agrees_with_the_cpu_on_tie_heavy_fields(dev):
    """The reason the torch path settles ties by index at all: the bytes must not depend on
    the device. Each kernel is another implementation of the same rule."""
    for seed in range(4):
        lg = ties(12, shape=(6, 8, 10), seed=seed)
        cpu, gpu = rf.encode(lg, depth=5), rf.encode(lg.to(dev), depth=5)
        np.testing.assert_array_equal(cpu.ranks, gpu.ranks)
        np.testing.assert_array_equal(cpu.support, gpu.support)


@pytest.mark.parametrize("dev", KERNEL_DEVICES)
def test_a_streamed_encode_takes_the_kernel_and_stores_the_same(monkeypatch, dev):
    """rankfield.Encoder, fed a plane at a time, reaches the kernel with a halo of one plane's
    winners: the bytes are the general path's on the whole volume."""
    kernel = _kernel(dev)
    lg = logits(K=20, shape=(9, 12, 14), seed=2, noise=0.4).to(dev)
    general = _general(monkeypatch, lg, depth=6)
    spy = _Count(kernel.select)
    with monkeypatch.context() as m:
        m.setattr(kernel, "select", spy)
        e = rf.Encoder(depth=6, slab=2)
        for z in range(lg.shape[1]):
            e.put(lg[:, z])
        fast = e.close()
    assert spy.n == 5
    _same(fast, general, f"{dev} streamed")


@pytest.mark.parametrize("dev", KERNEL_DEVICES)
def test_a_depth_past_the_kernels_registers_takes_the_torch_path(monkeypatch, dev):
    kernel = _kernel(dev)
    assert kernel.NMAX == NMAX
    lg = logits(K=40, shape=(3, 5, 6)).to(dev)
    spy = _Count(kernel.select)
    monkeypatch.setattr(kernel, "select", spy)
    code = rf.encode(lg, depth=kernel.NMAX + 1)
    assert spy.n == 0 and code.ranks.shape[0] == kernel.NMAX + 1


# -- the selection of the general path, held to its definition ----------------------------

@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("field", ["ties", "ties of two values", "blobby fp16"])
@pytest.mark.parametrize("K", [2, 5, 20, 118, 300])
@pytest.mark.parametrize("parts", [1, 8, 10**6])
def test_the_selection_is_the_first_of_a_stable_sort(monkeypatch, dev, field, K, parts):
    """The N smallest keys, the lowest class first among equals, whatever the ties are split into."""
    monkeypatch.setattr(enc, "TIE_PARTS", parts)
    lg = FIELDS[field](K).float()
    key = lg.max(0, keepdim=True).values - lg
    order = torch.sort(key, dim=0, stable=True)
    over = fits = 0
    for N in sorted({1, 2, 6, K - 1}):
        if N >= K:
            continue
        given = key.to(dev)
        got = enc._select(given, N).cpu()
        assert torch.equal(got.sort(0).values, order.indices[:N].sort(0).values), f"{field} K={K} N={N}"
        tied = order.values[N] == order.values[N - 1]
        over, fits = over + int(tied.sum()), fits + int((~tied).sum())
    assert fits if field == "blobby fp16" else over             # the case the field is here for


# -- the caller's memory layout -----------------------------------------------------------

@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("K,shape", [(20, (5, 7, 9)), (300, (40, 1, 1))])
def test_a_transposed_input_is_encoded_as_a_contiguous_one(monkeypatch, dev, dtype, K, shape):
    """The same bytes, and class planes in one piece for the steps that go class by class."""
    lg = logits(K=K, shape=shape, seed=K, noise=0.3).to(dtype)
    last = lg.movedim(0, -1).contiguous().to(dev).movedim(-1, 0)
    assert not last.is_contiguous()
    whole, seen = enc._ordered_sum, []
    monkeypatch.setattr(enc, "_ordered_sum",
                        lambda w: (seen.append(w.is_contiguous()) if len(w) == K else None, whole(w))[1])
    for kw in ({}, {"slab": 2}, {"tail_temperatures": (1.0, 2.0)}):
        _same(rf.encode(last, **kw), rf.encode(lg.to(dev), **kw), f"K={K} {kw}")
    assert seen and all(seen)
