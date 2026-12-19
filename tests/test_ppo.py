"""Tests for the PPO baseline (training/ppo.py): dealing, reward bookkeeping, advantages."""
import math
import numpy as np
import pytest

r7core = pytest.importorskip("r7core")
if not hasattr(r7core, "RState"):
    pytest.skip("r7core not built", allow_module_level=True)
torch = pytest.importorskip("torch")

from training.ppo import deal_round, PPONet, VecGames, advantages, Batch


def test_deal_round_cards_disjoint():
    rng = np.random.default_rng(0)
    s = deal_round(rng)
    hands, pals, piles, top, cset, deck = s.parts()[:6]
    seen = 0
    for m in list(hands) + list(pals):
        assert seen & m == 0
        seen |= m
    assert bin(hands[0]).count("1") == bin(hands[1]).count("1") == 7
    assert len(deck) == 49 - 16 and not any(seen >> c & 1 for c in deck)


def _chains(b):
    nxt = np.array(b.nxt)
    heads = set(range(len(b.act))) - set(int(k) for k in nxt if k >= 0)
    for h in heads:
        j, tot = h, 0.0
        while j != -1:
            tot += b.rew[j]; j = b.nxt[j]
        yield h, tot


def test_rewards_and_chains():
    torch.manual_seed(0)
    env = VecGames(16, 3, "shaped", 0.25)
    b = env.collect(PPONet(64, 1).eval(), 1500)
    assert all(k != -2 for k in b.nxt)                       # every game finished
    for h, tot in _chains(b):
        o = b.obs[h]
        if o[203] == 0 and o[204] == 0:                        # no round ended before this player's first move
            assert abs(tot) <= 1 + 1e-6
    env = VecGames(16, 3, "game")
    b = env.collect(PPONet(64, 1).eval(), 1500)
    assert sorted({round(t, 6) for _, t in _chains(b)}) in ([-1.0, 1.0], [-1.0], [1.0])


def test_advantages_monte_carlo_limit():
    # gamma = 1, gae = 1: return = sum of the player's remaining rewards, whatever the values
    b = Batch(val=[0.3, -0.2, 0.5], rew=[0.1, 0.0, 0.4], nxt=[2, -1, -1], act=[0, 0, 0])
    adv, ret = advantages(b, 1.0, 1.0)
    assert np.allclose(ret, [0.5, 0.0, 0.4])


def test_raw_policy_bot_plays_legal_moves():
    from game.engine import new_game, step
    from game.actions import legal_actions
    from neural.network import Red7Net
    from evaluation.ppo_bot import RawPolicyBot
    torch.manual_seed(0)
    bot, s = RawPolicyBot(Red7Net()), new_game(seed=1)
    for _ in range(10):
        if s.round_over or s.game_over:
            break
        legal = legal_actions(s)
        a = bot.choose_action(s, legal)
        assert a in legal
        s = step(s, a)


def test_fast_ppo_matches_torch():
    from training.ppo import PPONet
    from evaluation.ppo_bot import FastPPO
    torch.manual_seed(1)
    net = PPONet(64, 2).eval()
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.1)
    obs = np.random.default_rng(0).random(208).astype(np.float32)
    legal = [0, 5, 120, 2400]
    with torch.no_grad():
        lo, v = net(torch.from_numpy(obs)[None])
    ref = torch.softmax(lo[0, legal], -1).numpy()
    p, fv = FastPPO(net)(obs.astype(np.float64), legal)
    assert np.allclose(p, ref, atol=1e-5) and abs(fv - float(v[0])) < 1e-5
