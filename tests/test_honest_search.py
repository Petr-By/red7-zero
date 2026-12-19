"""Tests for mcts/honest_search.py and evaluation/az_bots.py."""
import random
import numpy as np
import pytest
import torch

from game.engine import new_game, step, play_full_game
from game.actions import legal_actions
from neural.encoder import action_to_index
from neural.network import Red7Net
from mcts.search import MCTSSearch
from mcts.honest_search import HonestMCTSSearch
from evaluation.uct_bots import determinize
from evaluation.bots import RandomBot
from evaluation.az_bots import HonestAZBot


@pytest.fixture(scope="module")
def net():
    torch.manual_seed(0)
    n = Red7Net()
    n.eval()
    return n


def _some_states(n=8):
    out = []
    for seed in range(40):
        s = new_game(seed=seed)
        rng = random.Random(seed)
        for _ in range(rng.randint(0, 6)):
            if s.round_over:
                break
            acts = [a for a in legal_actions(s) if a.action_type != "forfeit"]
            if not acts:
                break
            s = step(s, rng.choice(acts))
        if not s.round_over and len(legal_actions(s)) > 1:
            out.append(s)
        if len(out) == n:
            break
    return out


def _swap_hidden(s, seed):
    """Same public info and same mover hand, but the unseen cards (opp hand + deck order) re-dealt."""
    opp = 1 - s.current_player
    t = s.copy()
    pool = list(t.hands[opp]) + list(t.draw_deck)
    random.Random(seed).shuffle(pool)
    k = len(t.hands[opp])
    t.hands[opp], t.draw_deck = pool[:k], pool[k:]
    return t


def test_world_has_same_legal_actions_as_root():
    for s in _some_states():
        w = determinize(s, random.Random(5))
        assert {action_to_index(a) for a in legal_actions(w)} == {action_to_index(a) for a in legal_actions(s)}


def test_policy_is_invariant_to_hidden_cards(net):
    """The defining property: change only what the mover cannot see -> identical search result."""
    for s in _some_states():
        t = _swap_hidden(s, 99)
        a = HonestMCTSSearch(net, 24, 3, temperature=1.0, seed=7).search(s, add_noise=True)
        b = HonestMCTSSearch(net, 24, 3, temperature=1.0, seed=7).search(t, add_noise=True)
        np.testing.assert_array_equal(a, b)


def test_single_world_equals_base_search_on_that_world(net):
    """K=1 on a fixed world must reproduce the old PUCT visit counts exactly (same code path, lazy children)."""
    for s in _some_states(5):
        world = determinize(s, random.Random(3))
        honest = HonestMCTSSearch(net, 40, 1, temperature=1.0, determinizer=lambda st, r, w=world: w.copy())
        p_h = honest.search(s, add_noise=False)
        p_b = MCTSSearch(net, num_simulations=40, temperature=1.0).search(world, add_noise=False)
        np.testing.assert_allclose(p_h, p_b, atol=1e-7)


def test_budget_support_and_seed_determinism(net):
    s = _some_states(1)[0]
    legal_idx = {action_to_index(a) for a in legal_actions(s)}
    for sims, k in [(10, 4), (7, 3), (3, 8)]:           # sims not divisible by K, and K > sims
        h = HonestMCTSSearch(net, sims, k, temperature=1.0, seed=1)
        p = h.search(s, add_noise=True)
        assert h.last_root_visits.sum() == sims
        assert abs(p.sum() - 1) < 1e-5 and set(np.flatnonzero(p)) <= legal_idx
    p1 = HonestMCTSSearch(net, 20, 4, temperature=1.0, seed=11).search(s)
    p2 = HonestMCTSSearch(net, 20, 4, temperature=1.0, seed=11).search(s)
    np.testing.assert_array_equal(p1, p2)


def test_temperature_zero_is_one_hot_legal(net):
    s = _some_states(1)[0]
    p = HonestMCTSSearch(net, 12, 3, temperature=0, seed=2).search(s, add_noise=False)
    assert p.sum() == 1 and p.max() == 1
    assert int(np.argmax(p)) in {action_to_index(a) for a in legal_actions(s)}


def test_honest_bot_plays_full_games(net):
    bot = HonestAZBot(net, num_simulations=6, num_determinizations=2, seed=0)
    for i in range(2):
        r = play_full_game(bot, RandomBot(seed=i), seed=i) if i % 2 == 0 else play_full_game(RandomBot(seed=i), bot, seed=i)
        assert r["winner"] in (0, 1)
