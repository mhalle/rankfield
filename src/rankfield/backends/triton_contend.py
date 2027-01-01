"""CUDA: which classes contend in a cell (``rankfield.contend``), a program per cell.

The CUDA counterpart of ``metal_contend``, with its signature, and the torch path's decisions
exactly: the gaps are rounded to the same whole steps, half to even, and everything after that is
integer arithmetic.

A program works on the cell's entries, 8 corners of N planes, rather than on a list of its
classes: an entry looks its class up at each corner, and a class is reported once, by its entry at
the first corner that holds it.
"""
from __future__ import annotations

from .._torch import no_grad, torch
from .triton_gpu import available, triton, why_unavailable  # noqa: F401 - one notion of "usable"

NMAX = 8                    # as Metal's; deeper encodes use torch

if triton is not None:
    import triton.language as tl

    @triton.jit(do_not_specialize=["N", "V", "absent", "margin", "points"])
    def contend_cells(at_ptr, idx_ptr, gaps_ptr, kept_ptr, cls_ptr, ask_ptr,
                      N, V, absent, margin, points, gap_range, step, NP: tl.constexpr):
        cell = tl.program_id(0).to(tl.int64)
        e = tl.arange(0, 8 * NP)
        q = e // NP                                         # the entry's corner and plane
        j = e % NP
        v = tl.load(at_ptr + cell * 8 + q)
        valid = j < N
        o = j.to(tl.int64) * V + v
        ok = tl.load(kept_ptr + o, mask=valid, other=0).to(tl.int32) > 0
        cls = tl.where(ok, tl.load(idx_ptr + o, mask=valid, other=0).to(tl.int32), -1)

        corner = tl.arange(0, 8)
        value = tl.zeros([8 * NP, 8], tl.int32) + absent
        held = tl.zeros([8 * NP], tl.int32)                 # a bit per corner
        again = tl.zeros([8 * NP], tl.int32)                # an earlier corner has reported the class
        planes = tl.arange(0, NP)
        for r in tl.static_range(8):
            u = tl.load(at_ptr + cell * 8 + r)
            p = planes.to(tl.int64) * V + u
            pm = planes < N
            there = tl.load(kept_ptr + p, mask=pm, other=0).to(tl.int32) > 0
            c = tl.where(there, tl.load(idx_ptr + p, mask=pm, other=0).to(tl.int32), -2)
            # rint(min(gap, range) * step), ties to even; the product is exact and under 2^24
            g = tl.minimum(tl.load(gaps_ptr + p, mask=pm, other=0.0), gap_range) * step
            whole = g.to(tl.int32)
            part = g - whole.to(tl.float32)
            up = (part > 0.5) | ((part == 0.5) & ((whole & 1) == 1))
            steps = whole + up.to(tl.int32)
            hit = cls[:, None] == c[None, :]
            has = tl.max(hit.to(tl.int32), axis=1)
            mine = tl.sum(tl.where(hit, steps[None, :], 0), axis=1)     # one plane at most
            value = tl.where((corner[None, :] == r) & (has[:, None] > 0), -mine[:, None], value)
            held = held | (has << r)
            again = again | (has * (r < q).to(tl.int32))

        near = tl.zeros([8 * NP], tl.int32)
        some_open = tl.max((ok & (held != 255)).to(tl.int32), axis=0)
        for place in range(0, points * points * points * some_open):
            z = place // (points * points)
            y = (place // points) % points
            x = place % points
            wz = tl.where(corner // 4 == 1, z, points - 1 - z)
            wy = tl.where((corner // 2) % 2 == 1, y, points - 1 - y)
            wx = tl.where(corner % 2 == 1, x, points - 1 - x)
            read = tl.sum(value * (wz * wy * wx)[None, :], axis=1)
            read = tl.where(ok, read, -(1 << 30))
            best = tl.max(read, axis=0)
            near = near | (read >= best - margin).to(tl.int32)
        ask = tl.where(ok & (near > 0) & (again == 0), 255 - held, 0)
        out = cell * (8 * NP) + e
        tl.store(cls_ptr + out, tl.maximum(cls, 0))
        tl.store(ask_ptr + out, ask.to(tl.uint8))


@no_grad
def in_cells(at: torch.Tensor, idx: torch.Tensor, gaps: torch.Tensor, kept: torch.Tensor, *,
             gap_range: float, step: float, absent: int, margin: int, points: int):
    """``metal_contend.in_cells``, on a CUDA device: the same arguments, and ``(classes, ask)`` with
    the same meaning, 8 corners of N rounded up to a power of two wide."""
    if not available():
        raise RuntimeError(f"rankfield.backends.triton_contend: {why_unavailable()}")
    C, N, V = int(at.shape[0]), int(idx.shape[0]), int(idx.shape[1])
    if not (1 <= N <= NMAX):
        raise ValueError(f"rankfield.backends.triton_contend: the kernel holds 1 to {NMAX} planes; got {N}")
    if V >= 2 ** 31 or C >= 2 ** 31:
        raise ValueError("rankfield.backends.triton_contend: a slab past 2^31 voxels")
    if at.dtype != torch.int64 or idx.dtype != torch.int64 or gaps.dtype != torch.float32 or kept.dtype != torch.bool:
        raise TypeError("rankfield.backends.triton_contend: voxels and classes int64, gaps float32, kept bool")
    dev = at.device
    if dev.type != "cuda" or any(t.device != dev for t in (idx, gaps, kept)):
        raise ValueError("rankfield.backends.triton_contend: every tensor on one CUDA device")
    NP = max(2, triton.next_power_of_2(N))
    classes = torch.empty((C, 8 * NP), dtype=torch.int32, device=dev)
    ask = torch.empty((C, 8 * NP), dtype=torch.uint8, device=dev)
    if C:
        with torch.cuda.device(dev):
            contend_cells[(C,)](at.contiguous(), idx.contiguous(), gaps.contiguous(),
                                kept.contiguous().view(torch.uint8), classes, ask,
                                N, V, int(absent), int(margin), int(points), float(gap_range), float(step),
                                NP=NP, enable_fp_fusion=False, num_warps=1)
    return classes, ask
