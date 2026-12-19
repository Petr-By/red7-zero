"""Gumbel AlphaZero root (exp 049). A recorded position: after violet 5 the 5's extra card decides between
+14 (violet 2, then discard yellow 2) and +12 (green 4); the opponent has no cards, so every line is exact. Iteration
360's prior put 96% on green 4, and the PUCT search followed it. The Gumbel root must pick violet 2 anyway."""
import numpy as np
import pytest

r7core = pytest.importorskip("r7core")
from tests._positions import cid, load, fgame


def game():
    v = load()
    g, mis = fgame(r7core, v)
    assert mis == 0 and v["opp_hand_n"] == 0
    return g, v


def run(g, **kw):
    s = r7core.FSearcher(sims=800, k=2, noise=False, seed=0, **kw)
    obs, lg = s.begin(g)
    first = True
    while True:
        lg = list(lg)
        if first:   # the root: a network that strongly prefers green 4 (as iteration 360 did)
            p = np.full(len(lg), 0.01, np.float32)
            p[lg.index(cid("green", 4) + 198)] = 0.97
            first = False
        else:
            p = np.full(len(lg), 1.0 / len(lg), np.float32)
        nxt = s.answer(p / p.sum(), 0.0)
        if nxt is None: break
        obs, lg = nxt
    idx, pol, _ = s.result()
    return [int(a) for a in idx], np.asarray(pol), s


def test_position_is_what_we_think():
    g, v = game()
    assert g.phase == 2 and cid("violet", 2) + 198 in list(g.legal())


def test_gumbel_finds_the_plus14_line():
    g, _ = game()
    idx, pol, s = run(g, gumbel=True)
    v2 = cid("violet", 2) + 198
    assert idx[s.chosen()] == v2                        # selected move
    assert idx[int(np.argmax(pol))] == v2               # and the training target ranks it first


def test_puct_follows_the_prior_here():
    """Documents the failure the Gumbel root fixes (if this starts failing, PUCT changed)."""
    g, _ = game()
    idx, pol, s = run(g)
    assert idx[int(np.argmax(pol))] == cid("green", 4) + 198
    assert s.chosen() is None
