"""The margin reads stored gaps at their true value, past the clip.

A surface is where the margin crosses zero between two voxels, so cutting either end off moves
it. Flooring at ``-clip`` did (to 0.3.12); these hold the decoders to the logits instead."""
from __future__ import annotations

import numpy as np
import pytest
import torch

import rankfield as rf
from conftest import devices, logits


def _step(crossing=0.2, slope=40.0, n=12):
    """Two classes along x, the boundary ``crossing`` of the way from voxel 5 to 6, changing by
    ``slope`` logits a voxel: far more than the clip."""
    x = torch.arange(n, dtype=torch.float32)
    m = slope * (5 + crossing - x)
    far = torch.full((n,), -500.0)
    return torch.stack([m / 2, -m / 2, far, far, far, far, far])[:, None, None, :]


def _crossing(m):
    m = np.asarray(m, np.float64).ravel()
    return float(m[5] / (m[5] - m[6]))


@pytest.mark.parametrize("crossing", [0.05, 0.2, 0.5, 0.9])
def test_the_surface_is_where_the_logits_put_it(crossing):
    code = rf.encode(_step(crossing), depth=6)
    m = rf.margin(code, 0)
    assert abs(_crossing(m) - crossing) < 0.01
    clipped = np.clip(m, -code.clip, code.clip)
    if crossing in (0.05, 0.9):                                      # the test can fail
        assert abs(_crossing(clipped) - crossing) > 0.1


@pytest.mark.parametrize("dev", devices())
def test_groups_put_it_there_on_both_paths(dev):
    code = rf.encode(_step(0.1), depth=6)
    fast = rf.decode_groups(code, [[0, 2], [1]], device=dev).cpu().numpy()
    general = rf.decode_groups(code, [[0, 2], [1], [1, 3]], device=dev).cpu().numpy()    # overlapping
    assert abs(_crossing(fast[0]) - 0.1) < 0.01
    np.testing.assert_array_equal(fast, general[:2])


@pytest.mark.parametrize("depth", [1, 2, 4, 6])
def test_the_paths_agree_on_steep_logits_and_the_clamp_gives_the_bounded_field(depth):
    lg = logits(K=9, shape=(7, 9, 11), noise=0.5) * 6.0
    code = rf.encode(lg, depth=depth)
    beyond = False
    fast = rf.decode_groups(code, [[c] for c in range(9)]).numpy()
    general = rf.decode_groups(code, [[c] for c in range(9)] + [[0, 1]]).numpy()[:9]
    q = rf.decode_groups(code, [[c] for c in range(9)], quantize=True).numpy()
    for c in range(9):
        m = rf.margin(code, c)
        np.testing.assert_array_equal(fast[c], m)
        np.testing.assert_array_equal(general[c], m)
        beyond |= bool((np.abs(m) > code.clip).any())
        b = np.clip(m, -code.clip, code.clip)
        want = np.clip(np.round(b / code.clip * (rf.SUPPORT_MAX - rf.ZERO_LEVEL) + rf.ZERO_LEVEL), 1, rf.SUPPORT_MAX)
        np.testing.assert_array_equal(q[c], want)
    assert beyond or depth == 1


def test_a_side_with_no_kept_class_reads_the_clip():
    lg = torch.tensor([0.0, -20.0, -30.0])[:, None, None, None]
    code = rf.encode(lg, depth=2)
    assert float(rf.margin(code, 0).ravel()[0]) == code.clip
    assert float(rf.margin(code, 1).ravel()[0]) == -code.clip
    got = rf.decode_groups(code, [[0], [1, 2], [2]]).numpy().ravel()
    np.testing.assert_array_equal(got, [code.clip, -code.clip, -code.clip])
