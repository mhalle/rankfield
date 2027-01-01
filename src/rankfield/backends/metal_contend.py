"""Apple GPU: which classes contend in a cell (``rankfield.contend``), a thread per cell.

The torch path numbers a cell's classes with a sort, fills a (classes, 8) table with scatters and
reads it at every place with a matrix product. Here a thread does the same with a short list.

It decides what the torch path decides, exactly: the gaps are rounded to the same whole steps
(a product with a power of two, then ``rint``), and the weights are whole numbers, so every sum
is an integer here and an integer held exactly in float32 there.
"""
from __future__ import annotations

from .._torch import have_torch, no_grad, torch

NMAX = 8                    # kept planes a thread's list is sized for (8 corners x N); deeper uses torch

_SOURCE = r"""
#include <metal_stdlib>
using namespace metal;

kernel void rk_contend(
    device const long*  at      [[buffer(0)]],   // (C, 8) the voxel at each corner
    device const long*  idx     [[buffer(1)]],   // (N, V) class index, kept first
    device const float* gaps    [[buffer(2)]],   // (N, V) its true gap
    device const uchar* kept    [[buffer(3)]],   // (N, V)
    device const int*   iparams [[buffer(4)]],   // C, N, V, absent, margin, points
    device const float* fparams [[buffer(5)]],   // gap_range, step
    device int*         cls_out [[buffer(6)]],   // (C, 8 N) a class of the cell
    device uchar*       ask_out [[buffer(7)]],   // (C, 8 N) the corners to add it at, a bit each
    uint cell [[thread_position_in_grid]])
{
    const int C = iparams[0], N = iparams[1];
    if ((int)cell >= C) return;
    const long V = (long)iparams[2];
    const int absent = iparams[3], margin = iparams[4], P = iparams[5];
    const float gap_range = fparams[0], step = fparams[1];
    const long o = (long)cell * (8 * N);

    int name[{NMAX8}];
    int value[{NMAX8}][8];
    uchar held[{NMAX8}];
    int n = 0;
    for (int q = 0; q < 8; q++) {
        const long v = at[(long)cell * 8 + q];
        for (int j = 0; j < N; j++) {
            const long e = (long)j * V + v;
            if (!kept[e]) break;                          // the kept come first
            const int c = (int)idx[e];
            int s = 0;
            while (s < n && name[s] != c) s++;
            if (s == n) {
                name[n] = c;
                held[n] = 0;
                for (int k = 0; k < 8; k++) value[n][k] = absent;
                n++;
            }
            value[s][q] = -(int)rint(min(gaps[e], gap_range) * step);
            held[s] |= (uchar)(1 << q);
        }
    }
    bool open = false;
    for (int s = 0; s < n; s++) open = open || held[s] != 255;
    bool near[{NMAX8}];
    for (int s = 0; s < n; s++) near[s] = false;
    if (open) {
        for (int z = 0; z < P; z++)
            for (int y = 0; y < P; y++)
                for (int x = 0; x < P; x++) {
                    const int wz[2] = {P - 1 - z, z}, wy[2] = {P - 1 - y, y}, wx[2] = {P - 1 - x, x};
                    int w[8];
                    for (int q = 0; q < 8; q++) w[q] = wz[q >> 2] * wy[(q >> 1) & 1] * wx[q & 1];
                    int read[{NMAX8}];
                    int best = INT_MIN;
                    for (int s = 0; s < n; s++) {
                        int r = 0;
                        for (int q = 0; q < 8; q++) r += w[q] * value[s][q];
                        read[s] = r;
                        best = max(best, r);
                    }
                    for (int s = 0; s < n; s++) near[s] = near[s] || read[s] >= best - margin;
                }
    }
    for (int s = 0; s < 8 * N; s++) {
        cls_out[o + s] = s < n ? name[s] : 0;
        ask_out[o + s] = (s < n && near[s]) ? (uchar)(~held[s]) : (uchar)0;
    }
}
"""

_LIB = None


def available() -> bool:
    return bool(have_torch() and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                and hasattr(torch.mps, "compile_shader"))


def library():
    global _LIB
    if _LIB is None:
        if not available():
            raise RuntimeError("rankfield.backends.metal_contend: needs an MPS device and "
                               "torch.mps.compile_shader")
        _LIB = torch.mps.compile_shader(_SOURCE.replace("{NMAX8}", str(8 * NMAX)))
    return _LIB


@no_grad
def in_cells(at: torch.Tensor, idx: torch.Tensor, gaps: torch.Tensor, kept: torch.Tensor, *,
             gap_range: float, step: float, absent: int, margin: int, points: int, group_size: int = 64):
    """``at`` (C, 8) int64 voxels and the flat selection, (N, V) each, on 'mps' -> ``(classes,
    ask)``, each (C, 8 N): int32 class indices, and uint8 with bit ``q`` set where the class is to
    be added at corner ``q``. ``absent`` and ``margin`` are in steps, ``margin`` times the weights' sum."""
    C, N, V = int(at.shape[0]), int(idx.shape[0]), int(idx.shape[1])
    if not (1 <= N <= NMAX):
        raise ValueError(f"rankfield.backends.metal_contend: the kernel holds 1 to {NMAX} planes; got {N}")
    if V >= 2 ** 31 or C >= 2 ** 31:
        raise ValueError("rankfield.backends.metal_contend: a slab past 2^31 voxels")
    if at.dtype != torch.int64 or idx.dtype != torch.int64 or gaps.dtype != torch.float32 or kept.dtype != torch.bool:
        raise TypeError("rankfield.backends.metal_contend: voxels and classes int64, gaps float32, kept bool")
    dev = at.device
    classes = torch.empty((C, 8 * N), dtype=torch.int32, device=dev)
    ask = torch.empty((C, 8 * N), dtype=torch.uint8, device=dev)
    if C:
        iparams = torch.tensor([C, N, V, int(absent), int(margin), int(points)], dtype=torch.int32, device=dev)
        fparams = torch.tensor([float(gap_range), float(step)], dtype=torch.float32, device=dev)
        library().rk_contend(at.contiguous(), idx.contiguous(), gaps.contiguous(), kept.contiguous(), iparams, fparams,
                             classes, ask, threads=C, group_size=group_size)
    return classes, ask
