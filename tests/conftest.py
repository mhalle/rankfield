import contextlib

import numpy as np
import pytest
import torch

import rankfield as rf


def logits(K=8, shape=(6, 10, 12), seed=0, noise=0.0):
    """Blobby, spatially correlated logits - confident interiors AND near-tie boundaries."""
    g = torch.Generator().manual_seed(seed)
    zz, yy, xx = torch.meshgrid(*[torch.arange(s, dtype=torch.float32) for s in shape], indexing="ij")
    out = []
    for k in range(K):
        c = torch.rand(3, generator=g) * torch.tensor(shape, dtype=torch.float32)
        d = ((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2).sqrt()
        out.append(6.0 - 0.9 * d + (noise * torch.randn(shape, generator=g) if noise else 0.0))
    return torch.stack(out)


@contextlib.contextmanager
def older_writer(rule="runner-up"):
    """Inside, the encoder keeps what it kept before format 0.5: ``"runner-up"`` is 0.3.13's rule,
    ``"shell"`` that of 0.3.0 to 0.3.12. Old files exist and are read; nothing writes them now."""
    from rankfield import encoder as enc
    with pytest.MonkeyPatch.context() as m:
        m.setattr(enc, "PASSES", 0)
        m.setattr(enc, "FORMAT_VERSION", "0.4")
        if rule == "shell":
            m.setattr(enc, "_near_a_boundary", lambda around: torch.zeros(
                tuple(n - 2 for n in around.shape), dtype=torch.bool, device=around.device))
        yield


def older(lg, rule="runner-up", **kw):
    """A field as an older rankfield wrote it: format 0.4, ``rule`` as :func:`older_writer`'s."""
    with older_writer(rule):
        code = rf.encode(lg, **kw)
    code.meta["keep"] = "shell" if rule == "shell" else "shell+runner-up"
    return code


def uniform02(lg, depth=6, clip=8.0):
    """Format 0.2: the nearest classes within the clip, and a uniform byte over it."""
    from rankfield.code import byte_of_gap
    meta = {"version": "0.2", "mode": "ranked", "classes": int(lg.shape[0]), "depth": min(depth, len(lg)), "clip": clip,
            "gap_unit": "logit", "gap_curve": "uniform", "gap_range": clip, "gap_origin": 0.5, "keep": "clip",
            "support_max": 255, "rank_sentinel": 0, "exhaustive": False, "tail_max": 65535,
            "shape": list(lg.shape[1:])}
    lg = lg.float()
    gaps, order = torch.sort(lg.amax(0, keepdim=True) - lg, dim=0, stable=True)
    gaps, order = gaps[:depth], order[:depth]
    kept = gaps < clip
    tail = 1 - (torch.exp(-gaps) * kept).sum(0) / torch.exp(lg - lg.amax(0, keepdim=True)).sum(0)
    return rf.RankField(ranks=((order + 1) * kept).numpy().astype(np.uint8),
                        support=(byte_of_gap(gaps[1:], meta).round().clamp(min=1) * kept[1:]).numpy().astype(np.uint8),
                        tail=(tail.clamp(0, 1) * 65535).round().numpy().astype(np.uint16), meta=meta)


@pytest.fixture
def lg():
    return logits()


def devices():
    from rankfield.backends import metal
    out = ["cpu"]
    if torch.backends.mps.is_available() and metal.available():
        out.append("mps")
    if torch.cuda.is_available():
        out.append("cuda")
    return out


__all__ = ["logits", "devices", "older", "older_writer", "uniform02", "np"]
