"""The encoder: logits -> :class:`RankField`, in slabs on the logits' own device.

What is kept per voxel (format 0.3, the ``shell`` rule): every class that wins at the
voxel or at any of its 26 neighbors, with its true gap; then the closest non-winners
within ``clip``; until the planes are full. Kept entries are ordered by gap, and dropped
entries are the sentinel and come last (a reader may stop at the first one).

``shell+runner-up``, the default, adds one entry to that: next to a boundary - where some other
class wins within the 26 neighbors - the runner-up is kept too, past the clip if need be, when
a plane is free. The winner's margin is its lead over the runner-up, and without it that lead
was read off a farther class: see :func:`_keep_runner_up`.

``shell+runner-up+contenders`` adds one more: a class that could win in a cell some corner of
which does not keep it is kept there too, while planes are free, so that the restore reads it at
its true gap and not at the floor: see :mod:`~rankfield.contend`.

Why: a class dropped by the clip is floored at ``-clip`` by the restore, an UPPER bound on
its deficit, which over-credits it exactly where it matters - thin structures grew (a 12th
rib by 19 %). Carrying the neighbors' winners narrows that, because a class that wins at
one corner of an interpolation stencil is then present, with its gap, at every corner the
depth has room for.

Narrows, not removes. Three things the rule above does not promise, each pinned by a test
in ``tests/test_review_fixes.py`` and measured in the format document under "What the keep
rule does not promise":

* ``ranks[1]`` is the nearest KEPT class, not always the true runner-up: shell classes take
  the planes first, so where they fill them a closer non-winner is evicted by one that wins at
  a neighbor (and under plain ``shell`` the clip can drop it with planes to spare).
* A 27-voxel neighborhood can hold more winners than ``depth`` planes. The class dropped
  then is the farthest shell class - never the winner, which the depth cut keeps.
* A class kept at one corner and dropped at another still reads at the floor there, so it
  can still win an interpolation it should lose.

Depth is the knob that closes all three, and the format document carries the curve.

The gap byte follows the meta's curve (``log`` over ``gap_range``): a shell class can be
30 logits behind at the far corner and still be recorded, while the quantum near zero,
where a boundary is decided, stays at a few thousandths of a logit.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence

import numpy as np

from ._torch import torch
from .code import (CLIP, CONTENDERS, DEFAULT_DEPTH, DEFAULT_KEEP, FORMAT_VERSION, GAP_ORIGIN, GAP_RANGE,
                   GAP_UNIT, KEEP_RULES, SUPPORT_MAX, TAIL_MAX, ZERO_LEVEL, RankField, byte_of_gap, rank_dtype)
from .contend import PASSES, Pass, Planes

_RUNNER_UP = ("shell+runner-up", CONTENDERS)        # the rules that keep it next to a boundary


def _check(logits) -> torch.Tensor:
    if not isinstance(logits, torch.Tensor):
        raise TypeError(f"logits must be a torch.Tensor; got {type(logits).__name__}")
    if logits.ndim != 4:
        raise ValueError(f"logits must be (K, Z, Y, X); got shape {tuple(logits.shape)}")
    if not logits.dtype.is_floating_point:
        raise TypeError(f"logits must be floating point; got {logits.dtype}")
    return logits


def settle_ties(top: torch.Tensor, idx: torch.Tensor, N: int) -> None:
    """Order equal-valued entries of a sort by ascending class index, in place.

    ``topk`` leaves the order among EQUAL values undefined, and CUDA's is not the CPU's, so
    without this the stored bytes depend on where they were encoded. Lower index wins, which
    is argmax's own convention, so ``ranks[0]`` remains exactly the argmax every labelmap was
    made with. Bubble, because a tie can run longer than a pair; ``N`` is small.

    This orders what was selected; WHICH is selected is ``_select``'s, which takes the lowest
    indices among equal keys at the depth cut - so a tie straddling the boundary is resolved
    the same way on every device too (``topk`` alone left that to the backend: 216 of 693
    voxels of a tie-heavy field differed between cpu and mps).
    """
    for _ in range(N - 1):
        for j in range(N - 1):
            swap = (top[j] == top[j + 1]) & (idx[j] > idx[j + 1])
            lo = torch.where(swap, idx[j + 1], idx[j])
            hi = torch.where(swap, idx[j], idx[j + 1])
            idx[j], idx[j + 1] = lo, hi


def _winners_around(win_ext: torch.Tensor, halo_lo: int, zs: int) -> torch.Tensor:
    """``(zs + 2, Y + 2, X + 2)`` int64: the slab's winner map with one voxel of neighbors
    on every side, so voxel ``(z, y, x)`` of the slab sees its 27 at ``[z:z+3, y:y+3, x:x+3]``.

    ``win_ext`` is the winner map of the slab with one plane of halo on each side where the
    volume has one (``halo_lo`` says whether the first plane is halo). Edges replicate. The
    one statement of a voxel's neighborhood: the torch shell and the Metal kernel both read it."""
    pad = torch.nn.functional.pad(win_ext[None, None].to(torch.float32), (1, 1, 1, 1, 0, 0),
                                  mode="replicate")[0, 0].to(torch.int64)      # y/x replicate
    zpad = torch.cat([pad[:1], pad, pad[-1:]], 0)                             # z replicate
    return zpad[halo_lo:halo_lo + zs + 2]


def _shell(win_ext: torch.Tensor, K: int, halo_lo: int, zs: int) -> torch.Tensor:
    """``(K, zs, Y, X)`` bool: class c wins at the voxel or at one of its 26 neighbors."""
    around = _winners_around(win_ext, halo_lo, zs)
    Y, X = around.shape[1] - 2, around.shape[2] - 2
    shell = torch.zeros((K, zs, Y, X), dtype=torch.bool, device=win_ext.device)
    for dz in (0, 1, 2):
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                shell.scatter_(0, around[dz:dz + zs, dy:dy + Y, dx:dx + X][None], True)
    return shell


def _near_a_boundary(around: torch.Tensor) -> torch.Tensor:
    """``(zs, Y, X)`` bool: whether some other class wins at one of the voxel's 26 neighbors.
    ``around`` is :func:`_winners_around`'s map."""
    zs, Y, X = (int(v) - 2 for v in around.shape)
    here = around[1:-1, 1:-1, 1:-1]
    near = torch.zeros_like(here, dtype=torch.bool)
    for dz in (0, 1, 2):
        for dy in (0, 1, 2):
            for dx in (0, 1, 2):
                near |= around[dz:dz + zs, dy:dy + Y, dx:dx + X] != here
    return near


def _keep_runner_up(idx: torch.Tensor, g_sel: torch.Tensor, kept: torch.Tensor, near: torch.Tensor):
    """Where ``near``, keep the nearest class the clip dropped, if it is nearer than every
    kept non-winner - that is, the true runner-up - and put it second, where its gap places it.

    Why: next to a boundary the shell already names a class, so ``ranks[1]`` read as the
    runner-up when it was only the nearest class KEPT, and the winner's margin came out too
    large by the difference: 0.5 to 4.6 logits at a fifth of the boundary edges of a 3 mm rib,
    which moved its surface. Away from a boundary no surface needs the number, and storing it
    there would cost most of a plane.

    The selection already holds the class: after the shell the planes go to the nearest
    non-winners whatever their gap, and the clip only unmarks them. So this needs no logits,
    and runs alike after the torch path and after the select kernels. Where the shell filled
    the planes there is no dropped entry, and nothing changes. The lowest class index wins a
    tie. Arrays are ``(N, zs, Y, X)`` in stored order: kept by gap, then dropped by class."""
    N = int(idx.shape[0])
    if N < 2:
        return idx, g_sel, kept
    far = torch.full_like(g_sel[0], float("inf"))
    # strict comparisons over ascending class: the first of equal gaps, on every device
    best, at = far, torch.zeros_like(idx[0])
    for j in range(1, N):
        nearer = ~kept[j] & (g_sel[j] < best)
        best = torch.where(nearer, g_sel[j], best)
        at = torch.where(nearer, j, at)
    # kept entries are in order of gap, so the nearest kept non-winner is entry 1
    add = near & (at > 0) & (best < torch.where(kept[1], g_sel[1], far))
    del best, far
    planes = torch.arange(N, device=idx.device).reshape(N, 1, 1, 1)
    # entries 1 .. at-1 move back one, and entry `at` comes to 1
    src = torch.where(planes == 1, at, torch.where((planes > 1) & (planes <= at), planes - 1, planes))
    src = torch.where(add, src, planes)
    kept = torch.gather(kept, 0, src)
    kept[1] |= add
    return torch.gather(idx, 0, src), torch.gather(g_sel, 0, src), kept


def _select(key: torch.Tensor, N: int) -> torch.Tensor:
    """Indices (N, ...) of the N smallest keys along dim 0, choosing the LOWEST class index
    among equal keys at the cut. ``torch.topk`` picks arbitrarily among ties and differently
    per device, which made the same logits encode to different ranks on cpu and mps
    (``settle_ties`` orders what was selected; it cannot repair what was selected)."""
    # Memory: ``key`` is (K, slab) float32, the largest plane the encoder holds, and this runs
    # on a 16 GB laptop's GPU beside the network - so no K-sized temporaries beyond topk's
    # negated key and two bool masks, and the selection is written back into ``key`` (the
    # caller's throwaway copy). slab_bytes counts all of them.
    cut = torch.topk(-key, N, dim=0).values[N - 1:N].neg()     # the N-th smallest key
    chosen = key < cut                                          # always in
    at = key == cut                                             # the tie at the cut
    room = (N - chosen.sum(0, dtype=torch.int32)).to(torch.int16)
    seen = torch.zeros_like(room)
    for k in range(key.shape[0]):                               # walk the tie in class order
        seen += at[k]
        chosen[k] |= at[k] & (seen <= room)                     # its lowest indices
    del at
    key.masked_fill_(~chosen, float("inf"))
    return torch.topk(-key, N, dim=0).indices                   # exactly the chosen N; any order


def _ordered_sum(w: torch.Tensor) -> torch.Tensor:
    """Sum over dim 0 in index order, one elementwise add per plane: the same IEEE operations
    in the same order on every device."""
    acc = w[0].clone()
    for k in range(1, w.shape[0]):
        acc = acc + w[k]
    return acc


# What a slab costs at the encoder's peak, in bytes: a*K + b*N + c*T + d per voxel of the
# slab, plus e per voxel of the padded winner maps the shell is built from.
# Counted, not guessed: the tensors the encoder's ops return, alive at once, over 240
# configurations (K 2..118, depth 1..K, 1 or 3 temperatures, both keep rules, with and
# without a tail, fp16 and fp32 input) and planes down to 1x1 - tests/test_encode.py
# re-counts a sample of them. What the count cannot see: scratch a kernel allocates inside
# itself, and on a GPU the per-slab copies to the host, so the budget is working memory as
# the ops define it, not a promise about a device pool. What it is:
#   K: gaps, key, the shell mask and exp's input and output are alive together when the
#      partition function is taken - 17 bytes a class (4 + 4 + 1 + 4 + 4)
#   N: the selection's int64 indices, its sort and gathers - 24 to 46 bytes a kept plane
#   T: a partition function per tail temperature, and its temporaries
#   e: _shell's winner maps with their halo planes and replicate padding (int64 and fp32,
#      (planes + 4) x (Y + 2) x (X + 2)) - negligible on a real plane, dominant on a tiny one
# The old rule budgeted ONE byte a class (the shell mask), so at small K the slab became
# the whole volume: a 40-Mvoxel K=5 field wanted ~10 GB of MPS pool in one slab.
SLAB_BYTES_PER_CLASS = 18
SLAB_BYTES_PER_PLANE = 48
SLAB_BYTES_PER_TEMPERATURE = 16
SLAB_BYTES_FIXED = 64
SLAB_BYTES_PER_PADDED_VOXEL = 32
# A small-footprint default, not a property of any machine: the output is identical at any
# slab, so a caller that has measured its device's budget passes it as ``memory_budget``.
DEFAULT_MEMORY_BUDGET = 1 << 30


def slab_bytes(planes: int, rows: int, columns: int, classes: int, depth: int,
               temperatures: int = 1) -> int:
    """Upper bound on the encoder's peak working memory, in bytes, for a slab of ``planes`` z
    planes of ``rows`` x ``columns``, with ``classes`` logits kept to ``depth`` planes and
    ``temperatures`` tail planes."""
    per_voxel = (SLAB_BYTES_PER_CLASS * int(classes) + SLAB_BYTES_PER_PLANE * int(depth)
                 + SLAB_BYTES_PER_TEMPERATURE * int(temperatures) + SLAB_BYTES_FIXED)
    padded = (int(planes) + 4) * (int(rows) + 2) * (int(columns) + 2)
    return per_voxel * int(planes) * int(rows) * int(columns) + SLAB_BYTES_PER_PADDED_VOXEL * padded


def choose_slab(shape, classes: int, depth: int, temperatures: int = 1,
                memory_budget: int = DEFAULT_MEMORY_BUDGET) -> int:
    """The most z planes per slab whose :func:`slab_bytes` fits ``memory_budget``; at least 1
    (a plane is the smallest unit a slab has - a budget under one plane's cost is exceeded,
    not refused) and at most the volume."""
    Z, Y, X = (int(v) for v in shape)
    return _most_planes(Z, lambda planes: slab_bytes(planes, Y, X, classes, depth, temperatures),
                        memory_budget)


# encode_regions' peak, per voxel of the slab and class: the fp32 margin plane, which every
# step rewrites in place, and the uint8 plane it is converted to - 4 + 1, with no fixed term
# (no halo, no padding). Counted the same way as SLAB_BYTES_*, over K 1..118, planes 1x1 to
# 64x64, slabs of 1 and 3, fp32/fp16/bf16 input: exactly 5.0 bytes every time. Written out
# of place (m, then a temporary for each of the division, clamp, scale, offset, round and
# clamp) the same bytes cost 13. The count's blind spots are encode's: on a GPU, the per-slab
# host copy of the uint8 plane is outside it.
REGION_BYTES_PER_CLASS = 5


def region_slab_bytes(planes: int, rows: int, columns: int, classes: int) -> int:
    """Upper bound on :func:`encode_regions`' peak working memory, in bytes, for a slab of
    ``planes`` z planes of ``rows`` x ``columns`` with ``classes`` region logits."""
    return REGION_BYTES_PER_CLASS * int(classes) * int(planes) * int(rows) * int(columns)


def choose_region_slab(shape, classes: int, memory_budget: int = DEFAULT_MEMORY_BUDGET) -> int:
    """The most z planes per :func:`encode_regions` slab whose :func:`region_slab_bytes` fits
    ``memory_budget``; at least 1 and at most the volume, as :func:`choose_slab`."""
    Z, Y, X = (int(v) for v in shape)
    return _most_planes(Z, lambda planes: region_slab_bytes(planes, Y, X, classes), memory_budget)


def _most_planes(Z: int, cost, memory_budget: int) -> int:
    """The most planes, 1..Z, whose ``cost(planes)`` - affine in the planes - fits the budget."""
    fixed = cost(0)
    per_plane = cost(1) - fixed
    return max(1, min(Z, (int(memory_budget) - fixed) // max(1, per_plane)))


def _slab_and_budget(slab, memory_budget, choose) -> int:
    """A given ``slab`` as a positive int (the budget not consulted), else ``choose(budget)``."""
    if memory_budget is not None and not int(memory_budget) > 0:
        raise ValueError(f"memory_budget must be a positive number of bytes, got {memory_budget}")
    if slab is None:
        return int(choose(DEFAULT_MEMORY_BUDGET if memory_budget is None else memory_budget))
    if int(slab) != slab or int(slab) < 1:
        # 0 used to die in range(); a negative slab ran no slab at all and returned the
        # uninitialized np.empty planes as a field
        raise ValueError(f"slab must be a positive integer number of z planes, got {slab!r}")
    return int(slab)


def encode(logits: torch.Tensor, *, depth: int = DEFAULT_DEPTH, clip: float = CLIP,
           keep: str = DEFAULT_KEEP, curve: str = "log", gap_range: float = GAP_RANGE,
           gap_origin: float = GAP_ORIGIN, slab: int | None = None,
           memory_budget: int | None = None, with_tail: bool = True,
           tail_temperatures: Sequence[float] = (1.0,)) -> RankField:
    """``(K, Z, Y, X)`` logits -> :class:`RankField`.

    ``keep`` is ``"shell+runner-up"``, ``"shell+runner-up+contenders"`` (also what could win
    between samples, so that no class wins there by being read at the floor), ``"shell"``
    (format 0.3: without the runner-up past the clip next to a boundary) or ``"clip"`` (0.2's rule: within the clip only);
    ``curve`` ``"log"`` or ``"uniform"``; with ``keep="clip"``, ``curve="uniform"`` and
    ``gap_range=clip`` the bytes are format 0.2's. ``slab`` is the z planes encoded at once,
    a positive integer; left as None it is sized so the working set (:func:`slab_bytes`)
    stays within ``memory_budget`` bytes - 1 GiB by default, a small footprint rather than a
    measurement, so a caller that knows its device's budget should pass it. A given ``slab``
    is taken as is and the budget is not consulted. Neither changes a byte of the output.
    ``tail_temperatures`` are the softmax temperatures the dropped mass is measured at, each
    positive; the default ``(1.0,)`` writes the single ``tail`` plane of format 0.3, and any
    other temperature is written to ``tails`` beside it.

    The whole volume through :class:`Encoder`, which takes the same logits a plane or a slab
    at a time - what a predictor that never holds the volume hands over.
    """
    lg_all = _check(logits)
    enc = Encoder(depth=depth, clip=clip, keep=keep, curve=curve, gap_range=gap_range,
                  gap_origin=gap_origin, slab=slab, memory_budget=memory_budget, with_tail=with_tail,
                  tail_temperatures=tail_temperatures, planes=int(lg_all.shape[1]))
    enc.put(lg_all)
    return enc.close()


# planes assumed when sizing a slab for a stream of unknown length (the slab is the most
# planes the budget allows, so this only caps it)
_UNBOUNDED_PLANES = 1 << 30


class _Planes:
    """One output array, ``(*lead, Z, Y, X)``, written a slab at a time: preallocated when the
    plane count is known, else gathered and joined once at the end."""

    def __init__(self, lead: tuple, dtype, planes: int | None, Y: int, X: int):
        self.lead, self.dtype, self.Y, self.X = tuple(lead), dtype, Y, X
        self.arr = None if planes is None else np.empty((*self.lead, planes, Y, X), dtype)
        self.parts = []

    def write(self, z0: int, block: np.ndarray) -> None:
        if self.arr is not None:
            self.arr[..., z0:z0 + block.shape[-3], :, :] = block
        else:
            self.parts.append(block)

    def result(self, Z: int) -> np.ndarray:
        if self.arr is not None:
            return self.arr
        if not self.parts:
            return np.empty((*self.lead, Z, self.Y, self.X), self.dtype)
        return np.concatenate(self.parts, axis=len(self.lead))


class _Stream:
    """Logits in z order, a plane ``(K, Y, X)`` or a block ``(K, n, Y, X)`` at a time, encoded a
    slab at a time as soon as a slab is final. The subclasses say what a slab needs."""

    def __init__(self, slab, memory_budget, planes):
        _slab_and_budget(slab, memory_budget, lambda budget: 1)      # refuse a bad value now
        if planes is not None and (int(planes) != planes or int(planes) < 0):
            raise ValueError(f"planes must be a non-negative integer, got {planes!r}")
        self._slab, self._budget = slab, memory_budget
        self.planes = None if planes is None else int(planes)
        self._chunks: deque = deque()        # (K, n, Y, X) tensors put and not yet encoded, in order
        self._n = 0                          # planes in _chunks
        self._z = 0                          # planes encoded
        self.received = 0                    # planes put
        self._shape = None                   # (K, Y, X), from the first put
        self._closed = False

    def put(self, logits: torch.Tensor) -> None:
        """Append the next plane ``(K, Y, X)`` or planes ``(K, n, Y, X)`` along z.

        The encoder keeps a reference, not a copy, until the planes are encoded - at most a
        slab and one plane later - so the caller must not write into them before then."""
        if self._closed:
            raise RuntimeError("this encoder is closed")
        if not isinstance(logits, torch.Tensor):
            raise TypeError(f"logits must be a torch.Tensor; got {type(logits).__name__}")
        if not logits.dtype.is_floating_point:
            raise TypeError(f"logits must be floating point; got {logits.dtype}")
        if logits.ndim == 3:
            logits = logits[:, None]
        elif logits.ndim != 4:
            raise ValueError(f"put takes a plane (K, Y, X) or planes (K, n, Y, X); got shape "
                             f"{tuple(logits.shape)}")
        K, n, Y, X = (int(v) for v in logits.shape)
        if self._shape is None:
            self._shape = (K, Y, X)
            self._start(K, Y, X, logits.device)
        elif (K, Y, X) != self._shape:
            raise ValueError(f"every plane must be {self._shape} (K, Y, X); got {(K, Y, X)}")
        if self.planes is not None and self.received + n > self.planes:
            raise ValueError(f"more planes than the {self.planes} announced")
        if n:
            self._chunks.append(logits.detach())
            self._n += n
            self.received += n
        self._drain(final=False)

    def close(self) -> RankField:
        """Encode what is left and return the field."""
        if self._closed:
            raise RuntimeError("this encoder is closed")
        if self._shape is None:
            raise ValueError("no logits were put, so the classes and the plane size are unknown")
        if self.planes is not None and self.received != self.planes:
            raise ValueError(f"{self.received} planes put of the {self.planes} announced")
        self._drain(final=True)
        self._closed = True
        self._chunks.clear()
        return self._result()

    def _take(self, n: int) -> torch.Tensor:
        """The next ``n`` planes, ``(K, n, Y, X)``: a view when one put holds them all."""
        first = self._chunks[0]
        if first.shape[1] >= n:
            block = first[:, :n]
            if first.shape[1] > n:
                self._chunks[0] = first[:, n:]
            else:
                self._chunks.popleft()
        else:
            parts, need = [], n
            while need:
                c = self._chunks[0]
                k = min(need, int(c.shape[1]))
                parts.append(c[:, :k])
                if k == c.shape[1]:
                    self._chunks.popleft()
                else:
                    self._chunks[0] = c[:, k:]
                need -= k
            block = torch.cat(parts, 1)
        self._n -= n
        return block

    def _next_plane(self):
        """The plane after the ones taken, ``(K, Y, X)``, or None if it has not been put."""
        return self._chunks[0][:, 0] if self._chunks else None

    def _start(self, K, Y, X, device): raise NotImplementedError

    def _drain(self, final: bool): raise NotImplementedError

    def _result(self) -> RankField: raise NotImplementedError


class Encoder(_Stream):
    """:func:`encode`, fed in z order: ``put`` a plane ``(K, Y, X)`` or a block of planes, then
    ``close`` for the :class:`RankField`. The bytes and the meta are :func:`encode`'s on the
    whole volume - which is this, with the volume put at once.

    Each slab is encoded on the logits' own device as soon as the plane after it has arrived:
    the shell rule looks at the winners of the 26 neighbors, so a slab's last plane needs the
    next plane's winners (only its argmax; its logits are encoded with its own slab), and
    the first plane the previous plane's, which the encoder keeps. Only the compact planes go
    to the host. ``planes``, if known, lets the output be allocated once; the slab is sized by
    ``memory_budget`` as :func:`encode`'s, and the planes held while a slab fills (at most a
    slab and one plane, the caller's own tensors) are outside that budget. So is what the
    ``contenders`` rule needs: a copy of two planes of logits, and 64 MiB to work in. Its planes
    are written two later than they would be.
    """

    def __init__(self, *, depth: int = DEFAULT_DEPTH, clip: float = CLIP, keep: str = DEFAULT_KEEP,
                 curve: str = "log", gap_range: float = GAP_RANGE, gap_origin: float = GAP_ORIGIN,
                 slab: int | None = None, memory_budget: int | None = None, with_tail: bool = True,
                 tail_temperatures: Sequence[float] = (1.0,), planes: int | None = None):
        if keep not in KEEP_RULES:
            raise ValueError(f"keep must be one of {', '.join(map(repr, KEEP_RULES))}; got {keep!r}")
        if keep == "clip" and curve == "uniform" and float(gap_range) != float(clip):
            raise ValueError("with keep='clip' the uniform range is the clip")
        temps = [float(t) for t in tail_temperatures]
        if any(not t > 0 for t in temps):
            raise ValueError(f"tail_temperatures must be positive, got {temps}")
        self.depth, self.clip, self.keep, self.curve = int(depth), float(clip), keep, curve
        self.gap_range, self.gap_origin = float(gap_range), float(gap_origin)
        self.with_tail, self.temps = bool(with_tail), temps
        super().__init__(slab, memory_budget, planes)

    def _start(self, K, Y, X, device):
        N = max(1, min(self.depth, K))
        exhaustive = N >= K
        rdt = rank_dtype(K)
        self.K, self.N, self.exhaustive = K, N, exhaustive
        self.meta = {"version": FORMAT_VERSION, "mode": "ranked", "classes": K, "depth": N,
                     "clip": self.clip, "gap_unit": GAP_UNIT, "gap_curve": self.curve,
                     "gap_range": self.gap_range, "gap_origin": self.gap_origin, "keep": self.keep,
                     "rank_dtype": np.dtype(rdt).name, "support_max": SUPPORT_MAX, "rank_sentinel": 0,
                     "exhaustive": bool(exhaustive), "shape": None}
        P = self.planes
        self._ranks = _Planes((N,), rdt, P, Y, X)
        self._support = _Planes((N - 1 if N > 1 else 0,), np.uint8, P, Y, X)
        self._tail = (None if (exhaustive or not self.with_tail or 1.0 not in self.temps)
                      else _Planes((), np.uint16, P, Y, X))
        # format 0.4: the dropped mass at OTHER temperatures too - what a distillation at T
        # needs and cannot recover from the kept classes (at T=4 a torso store drops 3.4 % of
        # the mass on average, a third of its voxels over 1 %)
        self._tails = ({} if (exhaustive or not self.with_tail) else
                       {t: _Planes((), np.uint16, P, Y, X) for t in self.temps if t != 1.0})
        self._max_tail = 0.0
        self._max_tails = {t: 0.0 for t in self._tails}
        n_tails = (self._tail is not None) + len(self._tails)
        Z = P if P is not None else _UNBOUNDED_PLANES
        self.slab = _slab_and_budget(self._slab, self._budget,
                                     lambda budget: choose_slab((Z, Y, X), K, N, n_tails, budget))
        # The offset that puts every shell class under every other class. A CONSTANT of the
        # format, not a property of the data: the key's gaps are clamped at the range first, so
        # nothing beyond it can inflate the offset. Two earlier offsets could not do this. 1e6
        # sits where float32 steps by 0.0625, and the logits' own range let one outlying voxel
        # push the offset back up there - either way gaps under the step collapsed into a tie
        # that the depth cut broke by class index, and the winner itself could be the entry it
        # dropped. Here the step is ~8e-6 logits whatever the data, and the winner is pinned
        # below every key by -inf, so no step can reach it.
        self._big = self.gap_range + 1.0
        self._fused = _fused_select(device, self.keep, N)
        self._prev_win = None                # the last encoded plane's winners: the next slab's halo
        self._written = 0                    # planes written; behind self._z while the passes wait
        self._passes = ([Pass(K, self.clip, self.gap_range) for _ in range(PASSES)]
                        if self.keep == CONTENDERS and not exhaustive else [])

    def _drain(self, final: bool):
        # the shell rule needs the plane after a slab; the clip rule looks at no neighbor
        ahead = 1 if self.keep != "clip" else 0
        while self._n >= self.slab + ahead or (final and self._n):
            block = self._take(min(self.slab, self._n))
            self._slab_of(block, self._next_plane())
        if final and self._passes:
            self._settle(None, final=True)

    def _slab_of(self, block: torch.Tensor, after):
        """Encode ``block`` (K, zs, Y, X), the planes ``[self._z, self._z + zs)``; ``after`` is the
        plane that follows it, or None at the end of the volume."""
        K, N, exhaustive = self.K, self.N, self.exhaustive
        zs = int(block.shape[1])
        tail, tails = self._tail, self._tails

        def winners():
            """The slab's winner map with its halo planes, and whether the first is halo."""
            parts = [] if self._prev_win is None else [self._prev_win[None]]
            parts.append(block.float().argmax(0))
            if after is not None:
                parts.append(after.float().argmax(0)[None])
            return torch.cat(parts, 0), int(self._prev_win is not None)

        lg = block.float()
        top0, win = lg.max(0, keepdim=True)     # the winner's index comes free with its value
        gaps = top0 - lg                                        # (K, zs, Y, X) >= 0
        del lg, top0            # (K, slab) planes are the peak: each goes as soon as it is read
        z_full = _ordered_sum(torch.exp(-gaps)) if tail is not None else None
        z_temps = {t: _ordered_sum(torch.exp(-gaps / t)) for t in tails}
        near = None             # voxels next to a boundary, where the runner-up is kept
        if self._fused is not None:
            # The same selection and order as the torch path below, in one kernel
            # (backends/metal_encode.py on MPS, backends/triton_encode.py on CUDA): topk and
            # sort over millions of rows of a few classes were 9 of 13.5 s of a K=5 field's
            # encode on MPS (2026-09-23), and most of what the nnU-Net sink cost on an A10.
            win_ext, halo_lo = winners()
            around = _winners_around(win_ext, halo_lo, zs)
            del win_ext
            if self.keep in _RUNNER_UP and not exhaustive:
                near = _near_a_boundary(around)
            idx, g_sel, kept = self._fused.select(gaps, around, win[0], N=N, exhaustive=exhaustive,
                                                  gap_range=self.gap_range, big=self._big,
                                                  clip=self.clip)
            del gaps, around, win
        elif exhaustive and EXHAUSTIVE_SHORTCUT:
            # Every class is kept, so the selection keeps all of them, and the torch path's
            # order comes down to (true gap, class index): its stable sort by gap, then
            # settle_ties by index among equal gaps. One stable sort along the class axis is
            # exactly that - no shell, key, topk or tie walk needed. A K=5 field at depth 6
            # is exhaustive, which is how lung_vessels' fine stage spent 6.3 s on MPS
            # selecting all five of five (2026-09-23).
            g_sel, idx = torch.sort(gaps, dim=0, stable=True)
            kept = torch.ones_like(g_sel, dtype=torch.bool)
            del gaps, win
        else:
            idx, g_sel, kept = _select_and_order(gaps, win, winners, K, N, self.keep, exhaustive,
                                                 self.gap_range, self._big, self.clip)
            del gaps, win
            if self.keep in _RUNNER_UP and not exhaustive:
                win_ext, halo_lo = winners()
                near = _near_a_boundary(_winners_around(win_ext, halo_lo, zs))
                del win_ext
        if near is not None:
            idx, g_sel, kept = _keep_runner_up(idx, g_sel, kept, near)
            del near
        if self.keep != "clip" and after is not None:
            self._prev_win = block[:, -1].float().argmax(0)
        masses = ([z_full] if tail is not None else []) + [z_temps[t] for t in tails]
        self._z += zs
        planes = Planes(idx, g_sel, kept, masses, [block] if self._passes else [])
        del idx, g_sel, kept, masses, z_full, z_temps
        self._settle(planes, final=False)

    def _settle(self, planes, final: bool):
        """``planes`` through the contenders' passes, if any, and out. Each pass holds
        a plane back for the next; ``final`` lets them go."""
        for p in self._passes:
            planes = p.put(planes, final)
            if planes is None and not final:
                return
        if planes is not None:
            self._write(planes)

    def _write(self, planes: Planes):
        """The selection of some planes as the stored bytes, after those written before."""
        idx, g_sel, kept, z0, N, meta = planes.idx, planes.gaps, planes.kept, self._written, self.N, self.meta
        tail, tails, masses = self._tail, self._tails, list(planes.masses)
        z_full = masses.pop(0) if tail is not None else None
        z_temps = dict(zip(tails, masses))
        r = (idx + 1).to(torch.int32)
        if N > 1:
            sup = byte_of_gap(g_sel[1:], meta).round()
            # a kept class stays a class even past the range (byte 1); a dropped one is
            # the sentinel in both arrays
            sup = torch.where(kept[1:], sup.clamp(min=1.0), torch.zeros_like(sup))
            r[1:][~kept[1:]] = 0
            self._support.write(z0, sup.to(torch.uint8).cpu().numpy())
        self._ranks.write(z0, r.cpu().numpy().astype(self._ranks.dtype, copy=False))
        if tail is not None:
            # Summed in class order, one add at a time: a device's own reduction order would
            # move the rounded value between machines. That buys the RANK and SUPPORT planes
            # exactly - they are decided by comparisons, which are exact even when the values
            # are not - but it cannot buy the tail, which quantizes a float that came out of
            # exp(). IEEE 754 requires correct rounding for + - * / and sqrt and nothing else;
            # CUDA documents expf at 2 ULP, on the multi-function unit's hardware exp2. So the
            # uint16 tail can land one unit either side of a rounding boundary - 1 voxel in
            # 594 on a tie-heavy field, unchanged since 0.2.1, and 1/65535 is far under the
            # gap byte's own quantum. docs/format.md, "The restore", carries the citations.
            kept_mass = torch.exp(-g_sel)
            kept_mass[~kept] = 0.0
            t = ((z_full - _ordered_sum(kept_mass)) / z_full).clamp(0, 1)
            self._max_tail = max(self._max_tail, float(t.max()))
            tail.write(z0, (t * TAIL_MAX).round().cpu().numpy().astype(np.uint16))
        for temp, arr in tails.items():
            z_t = z_temps[temp]
            kept_t = torch.exp(-g_sel / temp)
            kept_t[~kept] = 0.0
            t = ((z_t - _ordered_sum(kept_t)) / z_t).clamp(0, 1)
            self._max_tails[temp] = max(self._max_tails[temp], float(t.max()))
            arr.write(z0, (t * TAIL_MAX).round().cpu().numpy().astype(np.uint16))
        self._written += int(idx.shape[1])

    def _result(self) -> RankField:
        K, Y, X = self._shape
        Z = self._z
        meta = self.meta
        meta["shape"] = [Z, Y, X]
        tail = None if self._tail is None else self._tail.result(Z)
        tails = {t: p.result(Z) for t, p in self._tails.items()}
        # what was dropped: 0 when nothing could be, the measured maximum when the tail was
        # written, and unknown - not zero - when it was not
        meta["max_tail"] = 0.0 if self.exhaustive else (self._max_tail if tail is not None else None)
        meta["tail_max"] = None if (tail is None and not tails) else TAIL_MAX
        stored = ([1.0] if tail is not None else []) + sorted(tails)
        meta["tail_temperatures"] = stored
        meta["max_tail_at_temperature"] = [(0.0 if self.exhaustive else
                                            (self._max_tail if t == 1.0 else self._max_tails[t]))
                                           for t in stored]
        return RankField(ranks=self._ranks.result(Z), support=self._support.result(Z), tail=tail,
                         meta=meta, tails=tails or None)


#: Off, every field takes the general torch path below; tests compare the fast paths to it.
EXHAUSTIVE_SHORTCUT = True
#: Off, MPS takes the torch path; tests compare the Metal kernel to it.
METAL_ENCODE = True
#: Off, CUDA takes the torch path; tests compare the Triton kernel to it.
TRITON_ENCODE = True


def _fused_select(device, keep: str, N: int):
    """The select kernel when one applies to this encode, else None: Metal on MPS, Triton on
    CUDA; the shell rules (0.2's clip rule stays on torch), and a depth the kernel's registers
    hold."""
    kind = torch.device(device).type
    if keep == "clip":
        return None
    if kind == "mps" and METAL_ENCODE:
        from .backends import metal_encode as kernel
    elif kind == "cuda" and TRITON_ENCODE:
        from .backends import triton_encode as kernel
    else:
        return None
    if N > kernel.NMAX or not kernel.available():
        return None
    return kernel


def _select_and_order(gaps, win, winners, K, N, keep, exhaustive, gap_range, big, clip):
    """The general torch path: which N classes a voxel keeps, and in what order.

    ``winners()`` gives the slab's winner map with its halo planes and whether the first plane
    is halo (only the shell rule asks). Returns ``(idx, g_sel, kept)``, each ``(N, zs, Y, X)``: class indices in stored order, their
    true gaps, and whether each is kept. The fast paths above are held to this, byte for byte.
    """
    if keep != "clip":
        win_ext, halo_lo = winners()
        sh = _shell(win_ext, K, halo_lo, int(gaps.shape[1]))
        # Two (K, slab) planes live at the peak, which is what `torch.where(sh, gaps -
        # big, gaps)` cost before. `key[sh] -= big` would read better and cost far more:
        # a boolean mask materializes int64 indices, three bytes of temporary per byte
        # of key.
        key = gaps.clamp(max=float(gap_range))
        key.add_(sh * -big)                             # shell first, by clamped gap
        key.scatter_(0, win, float("-inf"))             # the winner, exactly, at any scale
        del win_ext
    else:
        sh = None
        key = gaps          # no offset, so the winner's gap of 0 is always among the N
    # (the partition functions are taken by the caller BEFORE this: _select fills the
    # unchosen with inf IN PLACE, and with keep="clip" the key is `gaps` itself)
    idx = _select(key, N)                                     # the N smallest keys, by index on ties
    ktop = torch.gather(key, 0, idx)                          # (key's unchosen entries are now inf)
    del key
    settle_ties(ktop, idx, N)
    del ktop
    g_sel = torch.gather(gaps, 0, idx)                        # true gaps of the kept
    sh_sel = torch.gather(sh, 0, idx) if sh is not None else torch.zeros_like(g_sel, dtype=torch.bool)
    del sh                  # from here on the slab is (N, slab): nothing K-sized is left
    # With a plane per class there is nothing to gain by dropping one: the clip would
    # leave a class the field has room for at the -clip floor and cost a tail to
    # describe. `exhaustive` says nothing was dropped, so nothing is.
    kept = (torch.ones_like(g_sel, dtype=torch.bool) if exhaustive
            else sh_sel | (g_sel < clip))
    kept[0] = True                                            # the winner, always
    # order the kept by true gap so ranks[1] is the runner-up; the dropped go last
    # inf, not the offset: a KEPT shell class can trail by more than the range, and a
    # dropped entry has to sort behind it for the sentinels to stay a suffix
    order_key = torch.where(kept, g_sel, torch.full_like(g_sel, float("inf")))
    order_key, perm = torch.sort(order_key, dim=0, stable=True)
    idx = torch.gather(idx, 0, perm)
    g_sel = torch.gather(g_sel, 0, perm)
    sh_sel = torch.gather(sh_sel, 0, perm)
    kept = torch.gather(kept, 0, perm)
    settle_ties(order_key, idx, N)
    if keep in _RUNNER_UP:
        # settling moved class indices only. Between kept entries that is exact, their gaps
        # being equal; the dropped tie at inf with different gaps, and _keep_runner_up reads those
        del order_key, perm, sh_sel
        g_sel = torch.gather(gaps, 0, idx)
    return idx, g_sel, kept


def encode_regions(logits: torch.Tensor, *, clip: float = CLIP, threshold: float = 0.0,
                   slab: int | None = None, memory_budget: int | None = None) -> RankField:
    """Sigmoid-head logits -> one signed margin plane per region (no ranks, no tail).

    The logit is already the margin, referenced to the decision threshold and quantized
    uniformly: 1 = clip below the boundary, ``ZERO_LEVEL`` exactly on it, 255 = clip above;
    0 stays the fill sentinel. ``slab`` and ``memory_budget`` are :func:`encode`'s: left as
    None the slab is the most z planes whose :func:`region_slab_bytes` fits the budget (1 GiB
    by default), a given ``slab`` is a positive integer taken as is, and neither changes a
    byte of the output. The whole volume through :class:`RegionEncoder`.
    """
    lg_all = _check(logits)
    enc = RegionEncoder(clip=clip, threshold=threshold, slab=slab, memory_budget=memory_budget,
                        planes=int(lg_all.shape[1]))
    enc.put(lg_all)
    return enc.close()


class RegionEncoder(_Stream):
    """:func:`encode_regions`, fed in z order as :class:`Encoder` is. A region's margin is its own
    logit, so a slab needs no neighboring plane and is encoded as soon as it is full."""

    def __init__(self, *, clip: float = CLIP, threshold: float = 0.0, slab: int | None = None,
                 memory_budget: int | None = None, planes: int | None = None):
        self.clip, self.threshold = float(clip), float(threshold)
        super().__init__(slab, memory_budget, planes)

    def _start(self, K, Y, X, device):
        Z = self.planes if self.planes is not None else _UNBOUNDED_PLANES
        self.slab = _slab_and_budget(self._slab, self._budget,
                                     lambda budget: choose_region_slab((Z, Y, X), K, budget))
        self._support = _Planes((K,), np.uint8, self.planes, Y, X)

    def _drain(self, final: bool):
        while self._n >= self.slab or (final and self._n):
            block = self._take(min(self.slab, self._n))
            # One fp32 plane rewritten in place, then the uint8 one (region_slab_bytes). A copy
            # even from fp32: .float() would hand back the caller's logits to be written over.
            m = block.to(torch.float32, copy=True)
            del block
            m.sub_(self.threshold).div_(self.clip).clamp_(-1, 1)
            m.mul_(SUPPORT_MAX - ZERO_LEVEL).add_(ZERO_LEVEL).round_().clamp_(1, SUPPORT_MAX)
            self._support.write(self._z, m.to(torch.uint8).cpu().numpy())
            self._z += int(m.shape[1])
            del m

    def _result(self) -> RankField:
        K, Y, X = self._shape
        Z = self._z
        return RankField(ranks=None, support=self._support.result(Z), tail=None, meta={
            "version": FORMAT_VERSION, "mode": "regions", "classes": K, "depth": K,
            "clip": self.clip, "gap_unit": GAP_UNIT, "threshold": self.threshold,
            "support_max": SUPPORT_MAX, "signed_support": True, "support_zero": ZERO_LEVEL,
            "exhaustive": True, "max_tail": 0.0, "tail_max": None, "shape": [Z, Y, X]})
