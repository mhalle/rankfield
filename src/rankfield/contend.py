"""The contenders, the last part of the keep rule: a class that could win between samples is kept at all of them.

A class kept at one corner of a cell and not at another reads ``-clip`` at the other, however
far behind it truly is. Where two other classes meet, each far behind on the other's side, that
was enough for it to win between them: small false pieces, far from the structure they name. So
wherever such a class comes within :data:`MARGIN` logits of winning in a cell, as a reader would
read it, it is kept with its true gap at the corners that lacked it, if a plane is free.

A class added at one voxel is a candidate in the cells around it, so the rule runs
:data:`PASSES` times. That is a fixed number, not "until nothing changes": each pass needs one
more plane ahead, and a stream has to know how many. What two passes leave, the restore's own
rule takes: see ``rankfield.restorer``.

Only cells whose corners have different winners are looked at; elsewhere the common winner wins
throughout. A cell is read at :data:`POINTS` places along each axis.

*Exact on every device.* Whether a class contends is a comparison of sums, and a sum depends on
the order it is taken in. So the gaps are first rounded to whole steps, and the weights of the
places are whole 64ths: every product and every partial sum is then an integer float32 holds
exactly, and any order gives the same answer. The ranks stay equal between devices.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ._torch import torch

MARGIN = 1.0             # logits short of winning that still count as contending
PASSES = 2
POINTS = 5               # places read along each axis of a cell: 0, 1/4, .. 1
_WORKING_BYTES = 1 << 26        # what a batch of cells may allocate; no byte of the output depends on it
#: Off, every device takes the torch path; tests compare the Metal and Triton kernels to it.
KERNELS = True
_CORNERS = tuple((z, y, x) for z in (0, 1) for y in (0, 1) for x in (0, 1))


@dataclass
class Planes:
    """Some z planes part way through the encoder: the selection in stored order, and what the
    later steps still need of them."""

    idx: torch.Tensor                                   # (N, n, Y, X) int64: class indices, kept first
    gaps: torch.Tensor                                  # (N, n, Y, X) float32: their true gaps
    kept: torch.Tensor                                  # (N, n, Y, X) bool
    masses: list = field(default_factory=list)          # (n, Y, X) partition functions, one per tail
    logits: list = field(default_factory=list)          # (K, m, Y, X) tensors that hold the n planes in order
    changed: torch.Tensor | None = None                 # (n, Y, X) bool: where the last pass added; None: no pass yet

    @property
    def count(self) -> int:
        return int(self.idx.shape[1])

    def split(self, n: int) -> tuple[Planes, Planes]:
        """The first ``n`` planes, and the rest."""
        a, b, left = [], [], n
        for t in self.logits:
            m = int(t.shape[1])
            if left > 0:
                a.append(t[:, :left])
            if m > left:
                b.append(t[:, max(left, 0):])
            left -= m
        ca, cb = (None, None) if self.changed is None else (self.changed[:n], self.changed[n:])
        return (Planes(self.idx[:, :n], self.gaps[:, :n], self.kept[:, :n], [m[:n] for m in self.masses], a, ca),
                Planes(self.idx[:, n:], self.gaps[:, n:], self.kept[:, n:], [m[n:] for m in self.masses], b, cb))

    def held(self) -> Planes:
        """A copy that keeps no larger tensor alive."""
        return Planes(self.idx.clone(), self.gaps.clone(), self.kept.clone(), [m.clone() for m in self.masses],
                      [t.clone() for t in self.logits], None if self.changed is None else self.changed.clone())

    @staticmethod
    def join(a: Planes, b: Planes) -> Planes:
        return Planes(torch.cat([a.idx, b.idx], 1), torch.cat([a.gaps, b.gaps], 1), torch.cat([a.kept, b.kept], 1),
                      [torch.cat([m, n], 0) for m, n in zip(a.masses, b.masses)], a.logits + b.logits,
                      None if a.changed is None else torch.cat([a.changed, b.changed], 0))


class Pass:
    """One pass of the rule, fed in z order. The last plane waits for the next, whose cells it
    shares, so planes come out one behind."""

    def __init__(self, classes: int, clip: float, gap_range: float):
        self.K, self.clip = int(classes), float(clip)
        # the finest step that leaves every partial sum under 2**24: POINTS - 1 is a power of two
        most = max(float(clip), float(gap_range)) + MARGIN
        self.step = 2.0 ** np.floor(np.log2((1 << 23) / (most * (POINTS - 1) ** 3)))
        self.range = float(gap_range)
        self.waiting: Planes | None = None
        self.wanted = None              # what the cells below ask of the waiting plane
        self.first = True               # no plane has come out yet

    def put(self, new: Planes | None, final: bool) -> Planes | None:
        """The planes that are settled once ``new`` has come, or None if none are."""
        have = self.waiting if new is None else new if self.waiting is None else Planes.join(self.waiting, new)
        if have is None:
            return None
        n, Y, X = have.count, int(have.idx.shape[2]), int(have.idx.shape[3])
        want = [] if self.wanted is None else [self.wanted]
        if n > 1 or (final and self.first and n == 1):          # a volume of one plane has cells in the plane
            want.append(self._contenders(have))
        want = torch.unique(torch.cat(want)) if want else torch.zeros(0, dtype=torch.int64, device=have.idx.device)
        done = n if final else n - 1
        edge = done * Y * X * self.K
        mine, self.wanted = want[want < edge], want[want >= edge] - edge
        out, rest = have.split(done)
        self.waiting = None if final else rest.held()
        if not done:
            return None
        self.first = False
        return _add(out, mine, self.K)

    def _contenders(self, p: Planes) -> torch.Tensor:
        """``voxel * K + class``, each once: the classes to add, and where."""
        N, n, Y, X = (int(v) for v in p.idx.shape)
        dev = p.idx.device
        win = p.idx[0]
        # an axis one sample long has one cell, flat: both its corners are that sample
        upper = [torch.arange(1, s + 1, device=dev).clamp(max=s - 1)[:max(s - 1, 1)] for s in (n, Y, X)]
        lower = [torch.arange(0, max(s - 1, 1), device=dev) for s in (n, Y, X)]

        def corner(a, c):
            for axis, hi in enumerate(c):
                a = a.index_select(axis, (upper if hi else lower)[axis])
            return a
        first = corner(win, _CORNERS[0])
        mixed = torch.zeros_like(first, dtype=torch.bool)
        for c in _CORNERS[1:]:
            mixed |= corner(win, c) != first
        if p.changed is not None:
            # a cell the last pass left alone asks for what it asked then, and was refused for want of a plane
            touched = torch.zeros_like(mixed)
            for c in _CORNERS:
                touched |= corner(p.changed, c)
            mixed &= touched
            del touched
        cells = mixed.nonzero()                                                     # (cells, 3), the lower corner
        del mixed, first
        at = torch.stack([(torch.stack([(upper if hi else lower)[a][cells[:, a]] for a, hi in enumerate(c)])
                           * torch.tensor([[Y * X], [X], [1]], device=dev)).sum(0) for c in _CORNERS], 1)
        del cells
        found = [torch.zeros(0, dtype=torch.int64, device=dev)]
        flat = (p.idx.reshape(N, -1), p.gaps.reshape(N, -1), p.kept.reshape(N, -1))
        kernel = _kernel(dev, N)
        if kernel is not None:
            return self._by_kernel(kernel, at, *flat)
        w = _weights(dev)
        # two planes of (places, entries) float32 and one of bool, and the sort of the entries
        batch = max(1, _WORKING_BYTES // (min(8 * N, self.K) * (9 * POINTS ** 3 + 80) + 200 * N))
        for s in range(0, int(at.shape[0]), batch):
            found.append(self._in_cells(at[s:s + batch], *flat, w))
        return torch.cat(found)

    def _by_kernel(self, kernel, at, idx, gaps, kept):
        found = [torch.zeros(0, dtype=torch.int64, device=at.device)]
        bits = 1 << torch.arange(8, device=at.device)
        N = int(idx.shape[0])
        batch = max(1, _WORKING_BYTES // (8 * (1 << (N - 1).bit_length()) * 5))
        for s in range(0, int(at.shape[0]), batch):
            some = at[s:s + batch]
            cls, ask = kernel.in_cells(some, idx, gaps, kept, gap_range=self.range, step=self.step,
                                       absent=-int(np.rint(self.clip * self.step)),
                                       margin=int(np.rint(MARGIN * self.step)) * (POINTS - 1) ** 3, points=POINTS)
            cell, slot = ask.nonzero(as_tuple=True)
            one, corner = (ask[cell, slot].long()[:, None] & bits).nonzero(as_tuple=True)
            cell, slot = cell[one], slot[one]
            found.append(some[cell, corner] * self.K + cls[cell, slot].long())
        return torch.cat(found)

    def _in_cells(self, at, idx, gaps, kept, w):
        C, N = int(at.shape[0]), int(idx.shape[0])
        ids = torch.where(kept[:, at], idx[:, at] + 1, 0).permute(1, 0, 2).reshape(C, 8 * N)        # 0: nothing
        # the classes of a cell, numbered from 1 in class order; 0 is nothing
        order, perm = torch.sort(ids, dim=1)
        slot = torch.cumsum(torch.cat([order[:, :1] != 0, order[:, 1:] != order[:, :-1]], 1), 1)
        M = int(slot.max()) + 1
        name = torch.zeros((C, M), dtype=torch.int64, device=at.device).scatter_(1, slot, order)
        slot = torch.zeros_like(slot).scatter_(1, perm, slot)
        del order, perm
        place = slot * 8 + torch.arange(8, device=at.device).repeat(N)
        steps = (gaps[:, at].clamp(max=self.range) * self.step).round().permute(1, 0, 2).reshape(C, 8 * N)
        value = torch.full((C, M * 8), -float(np.rint(self.clip * self.step)), device=at.device)
        value = value.scatter_(1, place, -steps).reshape(C, M, 8)[:, 1:]
        here = torch.zeros((C, M * 8), dtype=torch.bool, device=at.device)
        here = here.scatter_(1, place, torch.ones_like(place, dtype=torch.bool)).reshape(C, M, 8)[:, 1:]
        some = here.any(2)
        read = (value @ w).masked_fill_(~some[..., None], -float("inf"))
        near = (read >= read.amax(1, keepdim=True) - float(np.rint(MARGIN * self.step)) * (POINTS - 1) ** 3).any(2)
        add = ((near & some)[..., None] & ~here).nonzero(as_tuple=True)
        return torch.unique(at[add[0], add[2]] * self.K + name[:, 1:][add[0], add[1]] - 1)


def _kernel(device, N: int):
    """The kernel that finds a cell's contenders on this device, if there is one for ``N`` planes."""
    kind = torch.device(device).type
    if not KERNELS or kind not in ("mps", "cuda"):
        return None
    if kind == "mps":
        from .backends import metal_contend as kernel
    else:
        from .backends import triton_contend as kernel
    return kernel if N <= kernel.NMAX and kernel.available() else None


def _weights(device) -> torch.Tensor:
    """``(8, places)``: each corner's trilinear weight at each place, times ``(POINTS - 1) ** 3``."""
    t = torch.arange(POINTS, dtype=torch.float32, device=device)
    one = (POINTS - 1 - t, t)
    return torch.stack([(one[z][:, None, None] * one[y][None, :, None] * one[x][None, None, :]).reshape(-1)
                        for z, y, x in _CORNERS])


def _add(p: Planes, want: torch.Tensor, K: int) -> Planes:
    """Keep the classes of ``want`` (``voxel * K + class``, ascending) as well, nearest first
    while planes are free. Nothing kept is dropped, and the winner stays first."""
    N, n, Y, X = (int(v) for v in p.idx.shape)
    changed = torch.zeros((n, Y, X), dtype=torch.bool, device=want.device)
    if not want.numel():
        return Planes(p.idx, p.gaps, p.kept, p.masses, p.logits, changed)
    voxel, cls = want // K, want % K
    top = p.idx[0].reshape(-1)[voxel]
    gap = torch.empty(len(want), dtype=torch.float32, device=want.device)
    start = 0
    for t in p.logits:                                          # (K, m, Y, X), m planes of the n
        size = int(t.shape[1]) * Y * X
        mine = ((voxel >= start) & (voxel < start + size)).nonzero(as_tuple=True)[0]
        v = voxel[mine] - start
        where = (v // (Y * X), v // X % Y, v % X)
        gap[mine] = t[(top[mine], *where)].float() - t[(cls[mine], *where)].float()
        start += size
    by_gap = torch.sort(gap, stable=True).indices               # and by class where gaps are equal
    order = by_gap[torch.sort(voxel[by_gap], stable=True).indices]
    voxel, cls, gap = voxel[order], cls[order], gap[order]
    which, here, many = torch.unique_consecutive(voxel, return_inverse=True, return_counts=True)
    nth = torch.arange(len(voxel), device=want.device) - (torch.cumsum(many, 0) - many)[here]
    idx, gaps, kept = (a.reshape(N, -1)[:, which] for a in (p.idx, p.gaps, p.kept))
    plane = kept.sum(0)[here] + nth                             # the kept come first, so this one is free
    fits = plane < N
    at = (plane[fits], here[fits])
    idx[at], gaps[at], kept[at] = cls[fits], gap[fits], True
    changed.reshape(-1)[voxel[fits]] = True
    # by gap, then class, with the dropped behind: as the encoder orders them
    key = torch.where(kept, gaps, torch.full_like(gaps, float("inf")))
    perm = torch.sort(idx, dim=0, stable=True).indices
    perm = torch.gather(perm, 0, torch.sort(torch.gather(key, 0, perm), dim=0, stable=True).indices)
    out = []
    for whole, part in ((p.idx, idx), (p.gaps, gaps), (p.kept, kept)):
        whole = whole.reshape(N, -1).clone()
        whole[:, which] = torch.gather(part, 0, perm)
        out.append(whole.reshape(N, n, Y, X))
    return Planes(*out, p.masses, p.logits, changed)
