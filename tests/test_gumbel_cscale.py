"""Gumbel root value weight (exp 056): NetF(..., gumbel=True, c_scale=x) and the azgc-search bot spec.
c_scale = 1.0 is the r7core default (same moves as azg-search); c_scale = 0 gives the search values no weight, so the
top-prior move survives every halving and is chosen. A deterministic non-flat fake network, no checkpoint.
Note: the root applies neutral_prior (search.rs): in the canvas step, when the mover is not winning, the prior of
"end the turn" (action 99) is reset to 1/n, so there the root's top prior can differ from the network's. The fake
network's priors made these tests hold on the positions used (checked, not assumed); the extra action-0 exclusion
in the gumbel_m = 1 test is harmless."""
import random
import numpy as np
import pytest

r7core = pytest.importorskip("r7core")
from evaluation import full_play
from evaluation.full_play import NetF


def fake(obs, legal):
    lg = np.array([((int(a) * 2654435761) % 1009) / 150.0 for a in legal])     # action 0 gets the lowest logit
    e = np.exp(lg - lg.max())
    return (e / e.sum()).astype(np.float32), 0.0


def positions(n=20):
    out, s = [], 0
    while len(out) < n:
        rng = random.Random(s); g = r7core.FGame.new_game(s); s += 1
        for _ in range(rng.randrange(0, 8)):
            if g.round_over: break
            g = g.step(rng.choice(list(g.legal())))
        if not g.round_over and len(g.legal()) >= 2: out.append(g)
    return out


def test_c_scale_1_is_the_default():
    for i, g in enumerate(positions()):
        assert NetF(fake, 200, 2, seed=i, gumbel=True, c_scale=1.0).act(g) == NetF(fake, 200, 2, seed=i, gumbel=True).act(g)


def test_c_scale_0_picks_the_top_prior():
    n = 0
    for i, g in enumerate(positions()):
        lg = [int(a) for a in g.legal()]
        p, _ = fake(None, lg)
        top = np.sort(p)[-2:]
        if top[0] == top[1]: continue
        assert NetF(fake, 200, 2, seed=i, gumbel=True, c_scale=0.0).act(g) == lg[int(np.argmax(p))]
        n += 1
    assert n >= 10


def test_azgc_spec_parses(monkeypatch):
    monkeypatch.setattr(full_play, "az_eval", lambda path, score_beta=0.0: fake)
    bot = full_play.make_fbot("azgc-search:none.pt:100:2:0.25", seed=3)
    assert bot.gumbel and bot.sims == 100 and hasattr(bot, "s")
    g = positions(1)[0]
    assert bot.act(g) in [int(a) for a in g.legal()]


# ------------------------------------------------------------------ number of root candidates (exp 057)

def test_azgc_spec_with_m_parses(monkeypatch):
    monkeypatch.setattr(full_play, "az_eval", lambda path, score_beta=0.0: fake)
    bot = full_play.make_fbot("azgc-search:x:100:2:0.5:4", seed=3)
    g = positions(1)[0]
    assert bot.gumbel and bot.act(g) in [int(a) for a in g.legal()]


def test_gumbel_m_16_is_the_default():
    for i, g in enumerate(positions()):
        assert NetF(fake, 200, 2, seed=i, gumbel=True, gumbel_m=16).act(g) == NetF(fake, 200, 2, seed=i, gumbel=True).act(g)


def test_gumbel_m_1_picks_the_top_prior():
    n = 0
    for i, g in enumerate(positions()):
        lg = [int(a) for a in g.legal()]
        p, _ = fake(None, lg)
        top = np.sort(p)[-2:]
        if top[0] == top[1] or lg[int(np.argmax(p))] == 0: continue
        assert NetF(fake, 200, 2, seed=i, gumbel=True, gumbel_m=1).act(g) == lg[int(np.argmax(p))]
        n += 1
    assert n >= 10
