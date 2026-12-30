"""``keep="shell+runner-up"``: next to a boundary the true runner-up is kept past the clip.

Checked against the logits voxel by voxel, not against the encoder's own helpers."""
from __future__ import annotations

import numpy as np
import pytest
import torch

import rankfield as rf
from conftest import devices, logits

DIGESTS = {"shell": "997cf11b69fc5b26", "clip": "8e5a8012aab6ed0c"}
STEEP = 6.0      # scales the fixture until many runners-up are past the clip


def _truth(lg):
    """Each voxel's classes by (gap, class), their gaps, and whether another class wins
    within the 26 neighbors - by brute force."""
    lg = lg.cpu().numpy()
    gaps = lg.max(0, keepdims=True) - lg
    order = np.argsort(gaps, axis=0, kind="stable")
    win = np.pad(order[0], 1, mode="edge")
    near = np.zeros(order[0].shape, bool)
    for at in np.ndindex(near.shape):
        near[at] = len(np.unique(win[tuple(slice(i, i + 3) for i in at)])) > 1
    return order, np.take_along_axis(gaps, order, 0), near


@pytest.mark.parametrize("dev", devices())
@pytest.mark.parametrize("depth", [3, 4, 6])
def test_the_runner_up_is_kept_next_to_a_boundary_and_nothing_else_moves(depth, dev):
    lg = logits(K=9, shape=(7, 9, 11), noise=0.5) * STEEP
    a = rf.encode(lg.to(dev), depth=depth, keep="shell")
    b = rf.encode(lg.to(dev), depth=depth)
    order, gaps, near = _truth(lg)
    assert b.meta["keep"] == "shell+runner-up"
    changed = (a.ranks != b.ranks).any(0)
    assert changed.any() and not changed[~near].any()
    free = a.ranks[-1] == 0
    assert not changed[~free].any(), "it takes a free plane and evicts nothing"
    # with a plane free, ranks[1] next to a boundary IS the runner-up
    np.testing.assert_array_equal(b.ranks[1][near & free], order[1][near & free] + 1)
    lv = rf.levels(b.meta)
    m = near & free & (gaps[1] < 60)
    np.testing.assert_allclose(lv[b.support[0]][m], gaps[1][m], atol=0.6)
    for at in zip(*np.nonzero(changed)):
        was, now = a.ranks[(slice(None),) + at], b.ranks[(slice(None),) + at]
        kept = list(was[was > 0])
        assert list(now[now > 0]) == [kept[0], order[(1,) + at] + 1] + kept[1:]
        assert gaps[(1,) + at] > a.clip, "within the clip it was kept already"


def test_the_margin_beside_a_boundary_is_the_lead_over_the_runner_up():
    """0 and 1 meet; 2 runs just behind 0, past the clip, and wins nowhere near."""
    n = 10
    x = torch.arange(n, dtype=torch.float32)
    l0 = 60.0 * (4.3 - x)
    l1 = -l0
    l2 = l0 - 12.0
    l2[5:] = -400.0
    far = torch.full((n,), -900.0)
    lg = torch.stack([l0, l1, l2, far, far - 1, far - 2, far - 3])[:, None, None, :]
    true = 12.0                                    # at voxel 4, the lead of 0 over 2
    old, new = (rf.margin(rf.encode(lg, depth=4, keep=k), 0).ravel()[4] for k in ("shell", "shell+runner-up"))
    assert abs(new - true) < 0.3
    assert old > 30, "the fixture must show what plain shell gets wrong"


def test_a_tie_for_runner_up_goes_to_the_lowest_class():
    x = torch.arange(6, dtype=torch.float32)
    l0 = 60.0 * (2.3 - x)
    behind = torch.where(x < 3, l0 - 12.0, torch.tensor(-400.0))
    lg = torch.stack([l0, -l0, behind - 100, behind, behind, behind - 1])[:, None, None, :]
    assert rf.encode(lg, depth=4).ranks[1].ravel()[2] == 3 + 1


def test_the_other_rules_write_what_they_did():
    """Bytes of 0.3.12's two rules on this input, as a digest."""
    import hashlib
    lg = (logits(K=9, shape=(7, 9, 11)) * 64).round() / 64 * 4.0
    for keep, want in DIGESTS.items():
        c = rf.encode(lg, depth=4, keep=keep)
        assert hashlib.sha256(c.ranks.tobytes() + c.support.tobytes()).hexdigest()[:16] == want


def test_no_plane_to_spare_and_a_plane_per_class_are_unaffected():
    lg = logits(K=5) * STEEP
    for depth in (1, 2, 5):                        # at 2, a shell class always has the second plane
        a, b = (rf.encode(lg, depth=depth, keep=k) for k in ("shell", "shell+runner-up"))
        np.testing.assert_array_equal(a.ranks, b.ranks)
        np.testing.assert_array_equal(a.support, b.support)


def test_an_unknown_rule_names_the_ones_there_are():
    with pytest.raises(ValueError, match="shell\\+runner-up"):
        rf.encode(logits(), keep="nearest")
