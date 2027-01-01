"""CUDA: the encoder's selection and order as one Triton kernel, a block of voxels per program.

The CUDA counterpart of ``metal_encode``, and held to the same contract: what it returns is what
``encoder._select_and_order`` returns, bit for bit - the class indices in stored order, their
true gaps (copied, never recomputed) and whether each is kept. On CUDA the torch path's ``topk``
and ``sort`` over (K, slab) planes were most of an encode: 2.7 of the 2.8 s that
``RankfieldSink`` added to a 25-class nnU-Net pass on an A10 (2026-12-21).

The decisions, from the same numbers:

* the key is ``min(gap, gap_range)``, plus ``-big`` for a class that wins at the voxel or at one
  of its 26 neighbors (one IEEE add, the torch path's ``key.add_(sh * -big)``; for any other
  class that add is of ``-0.0``, which changes nothing), and ``-inf`` for the winner;
* the N smallest (key, class) are kept. Classes arrive in index order, so a later class never
  wins a tie: it replaces the current worst entry - the largest key, the highest class among
  equal keys - only if its key is strictly smaller. That is ``_select``'s cut, lowest index
  first among equal keys;
* ``kept`` is the winner, a shell class, or a gap under ``clip`` - everything when exhaustive;
* the kept are ordered by (true gap, class index), the dropped after them by class index: each
  entry's position is the number of entries ahead of it, the torch path's stable sort with the
  dropped at ``inf`` and then ``settle_ties``.

Only comparisons, ``min`` and that one add run here; ``exp``, the gap byte and the tail stay on
torch. Launched with ``enable_fp_fusion=False``, as the restore kernels are.
"""
from __future__ import annotations

from .._torch import no_grad, torch
from .triton_gpu import available, triton, why_unavailable  # noqa: F401 - one notion of "usable"

NMAX = 16                   # kept planes a program holds in registers; deeper encodes use torch

if triton is not None:
    import triton.language as tl

    # sizes not specialized: Triton would otherwise compile a variant per divisibility of each
    # (a slab's voxel count changes with every case and at the last slab of each)
    @triton.jit(do_not_specialize=["K", "N", "Y", "X", "V"])
    def encode_select(gaps_ptr, around_ptr, win_ptr, idx_ptr, g_ptr, kept_ptr,
                      K, N, Y, X, V, exhaustive, gap_range, big, clip,
                      NP: tl.constexpr, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        vm = offs < V
        offs64 = offs.to(tl.int64)
        x = offs % X
        y = (offs // X) % Y
        z = offs // (X * Y)

        # the 27 winners around the voxel (padded to 32 with -1, which is no class)
        t = tl.arange(0, 32)
        dz = t // 9
        dy = (t // 3) % 3
        dx = t % 3
        a_off = ((z[:, None] + dz[None, :]).to(tl.int64) * (Y + 2) + (y[:, None] + dy[None, :])) * (X + 2) \
            + (x[:, None] + dx[None, :])
        shell = tl.load(around_ptr + a_off, mask=vm[:, None] & (t[None, :] < 27), other=-1).to(tl.int32)
        w = tl.load(win_ptr + offs64, mask=vm, other=0).to(tl.int32)

        cols = tl.arange(0, NP)[None, :] + tl.zeros([BLOCK, NP], tl.int32)
        valid = cols < N
        sk = tl.full([BLOCK, NP], float("inf"), tl.float32)     # key
        sc = tl.zeros([BLOCK, NP], tl.int32)                    # class
        sg = tl.zeros([BLOCK, NP], tl.float32)                  # true gap
        ss = tl.zeros([BLOCK, NP], tl.int32)                    # in the shell
        gp = gaps_ptr + offs64
        for c in range(K):
            g = tl.load(gp, mask=vm, other=0.0)
            gp += V
            in_shell = tl.max((shell == c).to(tl.int32), axis=1) > 0
            k = tl.minimum(g, gap_range)
            k = tl.where(in_shell, k + (-big), k)
            k = tl.where(w == c, float("-inf"), k)
            # the worst entry so far: the largest key, then the highest class
            kmax = tl.max(tl.where(valid, sk, float("-inf")), axis=1)
            at_max = valid & (sk == kmax[:, None])
            cmax = tl.max(tl.where(at_max, sc, -1), axis=1)
            replace = at_max & (sc == cmax[:, None]) & (k < kmax)[:, None]
            put = ((cols == c) & (c < N)) | (replace & (c >= N))
            sk = tl.where(put, k[:, None], sk)
            sc = tl.where(put, c, sc)
            sg = tl.where(put, g[:, None], sg)
            ss = tl.where(put, in_shell.to(tl.int32)[:, None], ss)

        kp = (sc == w[:, None]) | (ss > 0) | (sg < clip) | (exhaustive != 0)

        # stored position: how many entries go ahead of this one
        rank = tl.zeros([BLOCK, NP], tl.int32)
        for i in tl.static_range(NP):
            sel = cols == i
            gi = tl.max(tl.where(sel, sg, float("-inf")), axis=1)[:, None]
            ci = tl.max(tl.where(sel, sc, -1), axis=1)[:, None]
            ki = tl.max(tl.where(sel, kp.to(tl.int32), 0), axis=1)[:, None] > 0
            ahead = tl.where(ki != kp, ki,
                             tl.where(kp, (gi < sg) | ((gi == sg) & (ci < sc)), ci < sc))
            rank += (ahead & (i < N)).to(tl.int32)

        o = rank.to(tl.int64) * V + offs64[:, None]
        m = valid & vm[:, None]
        tl.store(idx_ptr + o, sc.to(tl.int64), mask=m)
        tl.store(g_ptr + o, sg, mask=m)
        tl.store(kept_ptr + o, kp.to(tl.uint8), mask=m)


@no_grad
def select(gaps: torch.Tensor, around: torch.Tensor, win: torch.Tensor, *, N: int,
           exhaustive: bool, gap_range: float, big: float, clip: float, block: int = 64):
    """``gaps`` (K, zs, Y, X) float32, ``around`` (zs + 2, Y + 2, X + 2) and ``win`` (zs, Y, X)
    int64, all on one CUDA device -> ``(idx, g_sel, kept)``, each (N, zs, Y, X): int64, float32,
    bool. ``metal_encode.select``'s signature and result."""
    if not available():
        raise RuntimeError(f"rankfield.backends.triton_encode: {why_unavailable()}")
    if not (1 <= N <= NMAX):
        raise ValueError(f"rankfield.backends.triton_encode: the kernel holds 1 to {NMAX} planes; got {N}")
    K, zs, Y, X = (int(v) for v in gaps.shape)
    if tuple(around.shape) != (zs + 2, Y + 2, X + 2) or tuple(win.shape) != (zs, Y, X):
        raise ValueError("rankfield.backends.triton_encode: the winner maps do not match the gaps")
    if gaps.dtype != torch.float32 or around.dtype != torch.int64 or win.dtype != torch.int64:
        raise TypeError("rankfield.backends.triton_encode: gaps float32, winner maps int64")
    if gaps.device.type != "cuda" or around.device != gaps.device or win.device != gaps.device:
        raise ValueError("rankfield.backends.triton_encode: gaps and winner maps on one CUDA device")
    V = zs * Y * X
    if V >= 2 ** 31 or K >= 2 ** 31:
        raise ValueError("rankfield.backends.triton_encode: a slab past 2^31 voxels")
    dev = gaps.device
    gaps, around, win = gaps.contiguous(), around.contiguous(), win.contiguous()
    idx = torch.empty((N, zs, Y, X), dtype=torch.int64, device=dev)
    g_sel = torch.empty((N, zs, Y, X), dtype=torch.float32, device=dev)
    kept = torch.empty((N, zs, Y, X), dtype=torch.bool, device=dev)
    if V == 0:
        return idx, g_sel, kept
    NP = max(2, triton.next_power_of_2(N))
    with torch.cuda.device(dev):
        encode_select[(triton.cdiv(V, block),)](
            gaps, around, win, idx, g_sel, kept.view(torch.uint8),
            K, N, Y, X, V, int(bool(exhaustive)), float(gap_range), float(big), float(clip),
            NP=NP, BLOCK=block, enable_fp_fusion=False, num_warps=4)
    return idx, g_sel, kept
