"""The Rust search must be statistically the same search as mcts/honest_search.py (the RNG streams differ, so
single runs differ): the visit distributions it produces on real positions must be as close to the Python ones as
two Python runs are to each other."""
import random
import numpy as np
import pytest

r7core = pytest.importorskip("r7core")
import torch

from game.engine import new_game, step
from game.actions import legal_actions
from mcts.honest_search import HonestMCTSSearch
from neural.encoder import action_to_index, ACTION_DIM
from neural.fast_net import FastNet
from neural.network import Red7Net
from tests.test_r7core import to_rust
from training.rust_selfplay import eval_obs


def rust_policy(fast, state, sims, k, seed):
    s = r7core.Searcher(sims=sims, k=k, temp=1.0, noise=False, seed=seed, exact=False)   # the original AlphaZero search, as the Python reference
    obs, legal = s.begin(to_rust(state))
    while True:
        pri, val = eval_obs(fast, obs[None, :], np.asarray(legal, dtype=np.int64), np.array([0, len(legal)]))
        nxt = s.answer(pri, float(val[0]))
        if nxt is None:
            break
        obs, legal = nxt
    idx, pol, leaks = s.result()
    assert leaks == 0
    out = np.zeros(ACTION_DIM, dtype=np.float64)
    out[np.asarray(idx)] = pol
    return out


def test_rust_search_matches_python_search_distribution():
    torch.manual_seed(0)
    net = Red7Net().eval()
    fast = FastNet(net)
    rng = random.Random(5)
    positions = []
    for g in range(60):
        s = new_game(seed=900 + g)
        for _ in range(rng.randint(0, 18)):
            if s.round_over:
                break
            s = step(s, rng.choice(legal_actions(s)))
        if not s.round_over and len(legal_actions(s)) > 3:
            positions.append(s)
    positions = positions[:30]
    tv_py_py, tv_py_rs, tv_rs_rs = [], [], []
    for i, s in enumerate(positions):
        py = []
        for sd in (1, 2):
            m = HonestMCTSSearch(net, num_simulations=200, num_determinizations=4, temperature=1.0, seed=sd, evaluator=fast)
            py.append(m.search(s, add_noise=False).astype(np.float64))
        rs = [rust_policy(fast, s, 200, 4, sd) for sd in (11, 12)]
        tv = lambda a, b: 0.5 * np.abs(a - b).sum()
        tv_py_py.append(tv(py[0], py[1]))
        tv_rs_rs.append(tv(rs[0], rs[1]))
        tv_py_rs.append(0.5 * (tv(py[0], rs[0]) + tv(py[1], rs[1])))
    a, b, c = np.mean(tv_py_py), np.mean(tv_rs_rs), np.mean(tv_py_rs)
    print(f"mean TV  py-py {a:.3f}  rs-rs {b:.3f}  py-rs {c:.3f}")
    assert c < 1.2 * max(a, b) + 0.02


def test_rust_selfplay_games_look_like_python_games():
    from training.self_play import SelfPlayWorker
    from training.rust_selfplay import generate_games
    torch.manual_seed(1)
    net = Red7Net().eval()
    fast = FastNet(net)
    rs = generate_games(fast, list(range(120)), sims=50, K=4, batch=16)
    py = SelfPlayWorker(net, num_simulations=50, num_determinizations=4, value_mode="mix", evaluator=fast).generate_games(list(range(120)), batch=16)
    n_rs, n_py = np.mean([len(g) for g in rs]), np.mean([len(g) for g in py])
    v_rs = np.mean([abs(float(e[2])) for g in rs for e in g])
    v_py = np.mean([abs(float(e[2])) for g in py for e in g])
    print(f"positions/game rs {n_rs:.1f} py {n_py:.1f}; mean |value| rs {v_rs:.3f} py {v_py:.3f}")
    assert abs(n_rs - n_py) < 0.2 * n_py
    assert abs(v_rs - v_py) < 0.08
    for g in rs[:3]:
        for obs, pol, val, mask in g:
            assert obs.shape == (208,) and abs(pol.sum() - 1) < 1e-4 and (pol[~mask] == 0).all() and -1 <= val <= 1
