"""The contenders and the bar: a class some corner of a cell does not store does not win there for
being read at the floor.

The rule is checked against a brute-force statement of it, and its effect against the logits."""
from __future__ import annotations

import numpy as np
import pytest
import torch

import rankfield as rf
from conftest import devices, logits, older
from rankfield import contend, restorer
from rankfield.code import byte_of_gap, keeps_contenders
from rankfield.tables import build_tables

# One cell of a TotalSegmentator `total_fast` run on an abdominal CT (case CRLM-CT-1109 of
# Colorectal-Liver-Metastases, CC BY 4.0, doi:10.7937/QXK2-QG03): eight classes' logits behind
# the winner's. Class 3, a lung lobe, wins at no corner and nowhere between them.
REAL = [[[[-10.44, -1.5], [0, -5.94]], [[-3.44, 0], [-16.5, -13.38]]],
        [[[-25.5, -18.66], [-20.59, -28.31]], [[-20.38, -22.31], [-39.78, -38.5]]],
        [[[0, 0], [-8.19, -17.69]], [[0, -7.31], [-28.94, -30.75]]],
        [[[-8, -7.66], [-15.09, -22.97]], [[-4.31, -11.16], [-29.47, -31.81]]],
        [[[-36.88, -18.5], [-3.69, 0]], [[-23.47, -9.66], [0, 0]]],
        [[[-37.47, -24.34], [-17.53, -16.94]], [[-30.75, -22.75], [-21.19, -20.47]]],
        [[[-42.38, -33], [-30.84, -29.09]], [[-37.59, -31.62], [-32.62, -30.81]]],
        [[[-33.06, -22.59], [-17.62, -17.66]], [[-32.47, -24.59], [-30.53, -26.25]]]]


def placed(code):
    code.labels = list(range(1, code.classes + 1))
    code.geometry = rf.Geometry.aligned(code.ranks.shape[1:], (1.0,) * 3)
    return rf.Part(code)


def read_as(parts, absent=None, **kw):
    """``restore``, by the fields' own rule, or with a class that a corner lacks barred (``"bar"``) or
    read at the floor (``"floor"``) whatever wrote them."""
    with pytest.MonkeyPatch.context() as m:
        if absent is not None:
            m.setattr(restorer, "keeps_contenders", lambda meta: absent == "bar")
        return rf.restore(parts, **kw).labels


def restored(lg, write=rf.encode, step=1 / 8, absent=None, dev="cpu", **kw):
    return read_as([placed(write(lg.to(dev), **kw))], absent, grid=step, device=dev)


def true_labels(lg, step=1 / 8):
    """The argmax of the interpolated logits on the grid ``restored`` uses, and the lead of it."""
    part = placed(rf.encode(lg))
    grid = rf.resolve_grid(part, step)[0]
    v = lg.double().numpy()
    for axis, t in enumerate(build_tables(grid.shape, lg.shape[1:], rf.mapping_of(part, grid), interp="linear",
                                          outside="background"), 1):
        f = t.f64.reshape([-1 if k == axis else 1 for k in range(4)])
        v = np.take(v, np.maximum(t.i0, 0), axis) * (1 - f) + np.take(v, t.i1, axis) * f
    top = np.sort(v, 0)
    return v.argmax(0) + 1, top[-1] - top[-2]


def steep(K=9, shape=(5, 6, 7), seed=0, noise=0.4):
    return logits(K=K, shape=shape, seed=seed, noise=noise) * 9.0


def same(a, b):
    for name in ("ranks", "support", "tail"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)


# -- what the rule stores -------------------------------------------------------------------

def by_brute_force(lg, depth, clip=8.0):
    """The rule as its module states it, voxel by voxel and cell by cell, in float64."""
    first = older(lg, depth=depth, clip=clip)
    lg = lg.double().numpy()
    gap = lg.max(0) - lg
    shape = gap.shape[1:]
    kept = {at: {int(r) - 1 for r in first.ranks[(slice(None), *at)] if r} for at in np.ndindex(shape)}
    places = np.stack(np.meshgrid(*[np.linspace(0, 1, 5)] * 3, indexing="ij"), -1).reshape(-1, 3)
    corners = [np.array(c) for c in np.ndindex(2, 2, 2)]
    weights = np.stack([np.where(c, places, 1 - places).prod(1) for c in corners])
    for _ in range(contend.PASSES):
        want = {at: set() for at in kept}
        for cell in np.ndindex(*(max(n - 1, 1) for n in shape)):
            at = [tuple(np.minimum(np.array(cell) + c, np.array(shape) - 1)) for c in corners]
            if len({first.ranks[(0, *a)] for a in at}) == 1:
                continue
            some = sorted(set().union(*(kept[a] for a in at)))
            read = np.array([[-min(gap[(c, *a)], 64.0) if c in kept[a] else -clip for a in at] for c in some]) @ weights
            for c, near in zip(some, (read >= read.max(0) - contend.MARGIN).any(1)):
                for a in at:
                    if near and c not in kept[a]:
                        want[a].add(c)
        for a, more in want.items():
            kept[a] |= set(sorted(more, key=lambda c: (gap[(c, *a)], c))[:depth - len(kept[a])])
    ranks = np.zeros((depth, *shape), int)
    for a, have in kept.items():
        order = sorted(have, key=lambda c: (gap[(c, *a)], c))
        ranks[(slice(len(order)), *a)] = np.array(order) + 1
    return first, ranks, gap


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("shape,depth", [((5, 6, 7), 6), ((5, 6, 7), 3), ((1, 9, 8), 5), ((7, 1, 9), 5), ((1, 1, 12), 4)])
def test_the_rule_stores_what_it_says(dev, shape, depth):
    lg = steep(shape=shape)
    first, want, gap = by_brute_force(lg, depth)
    got = rf.encode(lg.to(dev), depth=depth)
    assert (want != first.ranks).any(), "the field must show the rule at work"
    np.testing.assert_array_equal(got.ranks, want)
    at = got.ranks[1:] > 0
    stored = np.take_along_axis(gap, np.maximum(got.ranks.astype(int) - 1, 0), 0)[1:][at]
    byte = np.rint(byte_of_gap(stored, got.meta)).clip(1)
    assert np.abs(got.support[1 - 1:][at] - byte).max() <= 1 and not got.support[~at].any()
    mass = np.where(got.ranks > 0, np.exp(-np.take_along_axis(gap, np.maximum(got.ranks.astype(int) - 1, 0), 0)), 0)
    np.testing.assert_allclose(got.tail / 65535, 1 - mass.sum(0) / np.exp(-gap).sum(0), atol=2e-5)


@pytest.mark.parametrize("depth", [2, 3, 6])
def test_it_only_adds_and_the_winner_stays(depth):
    lg = steep(seed=2)
    a, b = (write(lg, depth=depth) for write in (older, rf.encode))
    np.testing.assert_array_equal(a.ranks[0], b.ranks[0])
    for plane in a.ranks:
        assert ((b.ranks == plane).any(0) | (plane == 0)).all()
    assert (np.diff((b.ranks > 0).astype(int), axis=0) <= 0).all(), "the sentinels stay last"
    assert (b.tail <= a.tail).all()


def test_a_plane_per_class_has_nothing_to_add():
    lg = steep(K=5)
    a, b = (write(lg) for write in (older, rf.encode))
    assert b.meta["exhaustive"]
    np.testing.assert_array_equal(a.ranks, b.ranks)


@pytest.mark.parametrize("dev", devices())
def test_a_stream_stores_what_the_whole_volume_stores(dev):
    lg = steep(shape=(9, 6, 7), seed=3).to(dev)
    whole = rf.encode(lg, tail_temperatures=(1.0, 2.0))
    for slab in (1, 2, 4, 64):
        for planes in (None, 9):
            for puts in ([1] * 9, [3, 1, 5]):
                enc, z = rf.Encoder(slab=slab, planes=planes, tail_temperatures=(1.0, 2.0)), 0
                for n in puts:
                    buffer = lg[:, z:z + n].clone()
                    enc.put(buffer)
                    z += n
                got = enc.close()
                same(got, whole)
                np.testing.assert_array_equal(got.tails[2.0], whole.tails[2.0])
                assert got.meta == whole.meta


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("depth", [3, 6])
def test_tied_winners_are_the_same_wherever_the_slabs_are_cut(dev, depth):
    """A slab takes its own winners from one call and its neighbors' from others: they must agree on ties."""
    lg = steep(K=12, shape=(9, 10, 11), noise=3).div(8).round()
    top = lg.max(0, keepdim=True).values
    assert ((lg == top).sum(0) > 1).float().mean() > 0.1
    cpu, whole = rf.encode(lg, depth=depth, slab=9), rf.encode(lg.to(dev), depth=depth, slab=9)
    np.testing.assert_array_equal(whole.ranks, cpu.ranks)
    np.testing.assert_array_equal(whole.support, cpu.support)       # the tail may be a step off: it comes out of exp()
    for slab in (1, 2, 4):
        same(rf.encode(lg.to(dev), depth=depth, slab=slab), whole)


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("shape", [(4, 5, 6), (1, 5, 6), (4, 1, 6), (4, 5, 1), (1, 1, 6), (1, 1, 1)])
def test_a_cell_is_read_at_all_its_corners(dev, shape):
    a = torch.from_numpy(np.random.default_rng(0).integers(0, 50, shape).astype(np.int32))
    ends = [[(i, min(i + 1, n - 1)) for i in range(max(n - 1, 1))] for n in shape]
    for op, all_of in ((torch.minimum, min), (torch.maximum, max)):
        want = [[[all_of(int(a[i, j, k]) for i in z for j in y for k in x) for x in ends[2]] for y in ends[1]] for z in ends[0]]
        assert contend._over_cells(a.to(dev), op).tolist() == want


def test_encoding_leaves_the_callers_logits_alone():
    lg = steep()
    before = lg.clone()
    rf.encode(lg, slab=2)
    assert torch.equal(lg, before)


def test_a_plane_is_released_once_its_slab_is_encoded():
    lg = steep(shape=(10, 6, 7), seed=4)
    whole = rf.encode(lg)
    planes = [lg[:, z].clone() for z in range(10)]
    enc = rf.Encoder(slab=2)
    for z, p in enumerate(planes):
        enc.put(p)
        if z >= 3:
            planes[z - 3].fill_(1e4)
    same(enc.close(), whole)


def test_the_batch_of_cells_changes_nothing(monkeypatch):
    lg = steep(seed=5)
    whole = rf.encode(lg)
    monkeypatch.setattr(contend, "_WORKING_BYTES", 1)
    same(rf.encode(lg), whole)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("K,depth", [(12, 4), (40, 6)])
def test_the_counted_peak_is_the_encoders_and_the_passes_own(K, depth, dtype):
    from test_encode import LiveBytes
    Y = 24
    lg = (logits(K=K, shape=(6, Y, Y), seed=K, noise=0.3) * 9).to(dtype)
    for slab in (1, 3):
        with LiveBytes(lg) as m:
            rf.encode(lg, depth=depth, slab=slab)
        waiting = contend.PASSES * K * Y * Y * lg.element_size()
        assert 0 < m.peak <= rf.slab_bytes(slab, Y, Y, K, depth) + waiting + contend._WORKING_BYTES


# -- what it is for -------------------------------------------------------------------------

@pytest.mark.parametrize("dev", devices())
def test_a_real_speck_is_gone(dev):
    lg = torch.tensor(REAL)
    speck = 3 + 1
    assert not (true_labels(lg)[0] == speck).any()
    assert (restored(lg, older, dev=dev) == speck).sum() > 100, "the fixture must show the speck"
    assert not (restored(lg, older, absent="bar", dev=dev) == speck).any()
    for absent in (None, "floor"):
        assert not (restored(lg, absent=absent, dev=dev) == speck).any()


def test_a_seam_needs_both_the_writer_and_the_bar():
    """A and B meet all across the field, 40 apart. C is close at one voxel and 100 behind at every
    other: each pass moves its false piece a cell along the seam, and two do not reach the end."""
    n = 6
    lg = torch.full((8, n, n, n), -500.0)
    lg[0, ..., :3], lg[0, ..., 3:] = 0, -40
    lg[1, ..., :3], lg[1, ..., 3:] = -40, 0
    lg[2] = -100
    lg[2, 2, 2, 2] = -1
    true, lead = true_labels(lg, 1 / 4)
    wrong = {(write, absent): int(((restored(lg, write, 1 / 4, absent) != true) & (lead > 0.1)).sum())
             for write in (older, rf.encode) for absent in ("floor", None)}
    assert wrong[older, None] == wrong[older, "floor"] > wrong[rf.encode, "floor"] > 0
    assert wrong[rf.encode, None] == 0


@pytest.mark.parametrize("seed", range(4))
def test_labels_are_nearer_the_logits(seed):
    lg = steep(K=14, shape=(7, 8, 9), seed=seed, noise=0.5)
    true, lead = true_labels(lg, 1 / 4)
    clear = lead > 0.3                                      # past what a byte of gap can blur
    wrong = [((restored(lg, k, 1 / 4, depth=8) != true) & clear).sum() for k in (older, rf.encode)]
    assert wrong[1] < 0.5 * wrong[0], wrong


# -- the restore's own rule -----------------------------------------------------------------

def barred_by_brute_force(code, step):
    part = placed(code)
    grid = rf.resolve_grid(part, step)[0]
    tabs = build_tables(grid.shape, code.ranks.shape[1:], rf.mapping_of(part, grid), interp="linear", outside="background")
    lv = rf.levels(code.meta)
    out, lead = np.zeros(grid.shape, int), np.zeros(grid.shape)
    for o in np.ndindex(grid.shape):
        corners = [(w, tuple(int(t.i1[i] if c else t.i0[i]) for t, i, c in zip(tabs, o, cs)))
                   for cs in np.ndindex(2, 2, 2)
                   for w in [np.prod([t.f64[i] if c else 1 - t.f64[i] for t, i, c in zip(tabs, o, cs)])]]
        corners = [(w, {int(r): -float(lv[code.support[(j - 1, *at)]]) if j else 0.0
                        for j, r in enumerate(code.ranks[(slice(None), *at)]) if r}, int(code.ranks[(0, *at)]))
                   for w, at in corners if w > 0]
        may = set.intersection(*(set(d) for _, d, _ in corners)) | {first for *_, first in corners}
        score = sorted((-sum(w * d.get(c, -code.clip) for w, d, _ in corners), c) for c in may)
        out[o] = score[0][1]
        lead[o] = score[1][0] - score[0][0] if len(score) > 1 else np.inf
    return out, lead


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("write", [older, rf.encode])
def test_the_bar_is_what_it_says(dev, write):
    lg = steep(K=12, shape=(4, 5, 5), seed=6)
    code = write(lg, depth=4)
    want, lead = barred_by_brute_force(code, 1 / 2)
    got = read_as([placed(code)], "bar", grid=1 / 2, device=dev)
    assert (got == want)[lead > 1e-4].all()
    assert (got != read_as([placed(code)], "floor", grid=1 / 2, device=dev)).any()


def test_an_older_field_is_read_as_it_always_was():
    """Its version says so; what it calls its rule does not matter."""
    lg = steep(K=12, seed=7)
    for write, own in ((older, "floor"), (lambda *a, **k: older(*a, "shell", **k), "floor"), (rf.encode, "bar")):
        kw = dict(write=write, step=1 / 2, depth=4)
        other = {"bar": "floor", "floor": "bar"}[own]
        np.testing.assert_array_equal(restored(lg, **kw), restored(lg, absent=own, **kw))
        assert (restored(lg, **kw) != restored(lg, absent=other, **kw)).any()
    for version, bars in (("0.2", False), ("0.3", False), ("0.4", False), ("0.5", True)):
        assert keeps_contenders({"version": version}) == bars


def test_the_bar_leaves_the_stored_voxels_and_nearest_alone():
    lg = steep(seed=8)
    part = placed(rf.encode(lg, depth=3))
    np.testing.assert_array_equal(read_as([part], "bar", grid=1.0), lg.argmax(0).numpy() + 1)
    a, b = (read_as([part], k, grid=0.4, interp="nearest") for k in ("bar", "floor"))
    np.testing.assert_array_equal(a, b)


def test_the_bar_holds_on_a_world_grid_too():
    lg = torch.tensor(REAL)
    part = placed(older(lg))
    c, s = np.cos(0.3), np.sin(0.3)
    turned = rf.Geometry(shape=(16, 16, 16), origin=(0.1, 0.1, 0.1),
                         directions=np.array([[1, 0, 0], [0, c, s], [0, -s, c]]) / 20)
    seen = {k: (read_as([part], k, grid=turned) == 4).sum() for k in ("floor", "bar")}
    assert seen["floor"] > 0 == seen["bar"]


# -- the GPU kernels against the torch path -------------------------------------------------

def kernels(dev):
    """The contend and restore kernel modules of ``dev``."""
    if dev == "mps":
        from rankfield.backends import metal as restores, metal_contend as contends
    else:
        from rankfield.backends import triton_contend as contends, triton_gpu as restores
    return contends, restores


KERNEL_DEVICES = [d for d in devices() if d != "cpu" and kernels(d)[0].available()] or \
    [pytest.param("none", marks=pytest.mark.skip("no MPS, and no CUDA with Triton"))]


class Spy:
    """Counts a function's calls and passes them on."""
    def __init__(self, f):
        self.f, self.n = f, 0

    def __call__(self, *a, **kw):
        self.n += 1
        return self.f(*a, **kw)


@pytest.mark.parametrize("dev", KERNEL_DEVICES)
@pytest.mark.parametrize("K,depth,shape", [(9, 2, (5, 6, 7)), (9, 6, (5, 6, 7)), (14, 8, (6, 7, 8)), (14, 9, (6, 7, 8)),
                                           (300, 6, (4, 5, 6)), (9, 5, (1, 9, 8)), (9, 5, (1, 1, 12))])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_the_contend_kernel_stores_what_the_torch_path_stores(monkeypatch, dev, K, depth, shape, dtype):
    kernel = kernels(dev)[0]
    spy = Spy(kernel.in_cells)
    monkeypatch.setattr(kernel, "in_cells", spy)
    for seed in range(3):
        for lg in (steep(K=K, shape=shape, seed=seed, noise=0.5), steep(K=K, shape=shape, seed=seed).round()):
            lg = lg.to(dtype).to(dev)                       # the rounded one is full of ties
            for clip in (8.0, 3.7):
                kw = dict(depth=depth, clip=clip)
                before = spy.n
                fast = rf.encode(lg, **kw)
                assert (spy.n > before) == (depth <= kernel.NMAX), "the path taken"
                with monkeypatch.context() as m:
                    m.setattr(contend, "KERNELS", False)
                    before = spy.n
                    slow = rf.encode(lg, **kw)
                    assert spy.n == before
                same(fast, slow)
                np.testing.assert_array_equal(fast.ranks, rf.encode(lg.cpu(), **kw).ranks)


@pytest.mark.parametrize("dev", KERNEL_DEVICES)
@pytest.mark.parametrize("write", [older, rf.encode])
@pytest.mark.parametrize("absent", ["bar", "floor", None])
@pytest.mark.parametrize("K", [12, 300])
def test_the_restore_kernel_bars_what_the_torch_path_bars(monkeypatch, dev, write, absent, K):
    kernel = kernels(dev)[1]
    spy = Spy(kernel.run_ranked)
    monkeypatch.setattr(kernel, "run_ranked", spy)
    for seed in range(3):
        for lg in (steep(K=K, shape=(5, 6, 7), seed=seed), steep(K=K, shape=(5, 6, 7), seed=seed).round()):
            parts = [placed(write(lg, depth=4)), placed(older(lg.flip(0), depth=4))]
            for some in (parts[:1], parts):                 # one field, and one painted over another
                for step in (1.0, 1 / 2, 0.37):
                    before = spy.n
                    fast = read_as(some, absent, grid=step, device=dev)
                    assert spy.n == before + len(some), "the kernel must have run"
                    np.testing.assert_array_equal(fast, read_as(some, absent, grid=step))
