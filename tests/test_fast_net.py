"""FastNet / lockstep self-play must be a faster way to get the same answers."""
import random

import numpy as np
import torch

from game.actions import legal_actions
from game.engine import new_game, step
from mcts.honest_search import HonestMCTSSearch
from neural.encoder import action_to_index
from neural.fast_net import FastNet, TorchEvaluator
from neural.network import Red7Net
from training.self_play import SelfPlayWorker


def _net(seed=0):
    torch.manual_seed(seed)
    net = Red7Net()
    for m in net.modules():                      # non-trivial batch-norm statistics, like a trained net
        if isinstance(m, torch.nn.BatchNorm1d):
            m.running_mean.uniform_(-0.5, 0.5); m.running_var.uniform_(0.5, 2.0)
            m.weight.data.uniform_(0.5, 1.5); m.bias.data.uniform_(-0.3, 0.3)
    return net.eval()


def _states(n, seed=0):
    rng, out = random.Random(seed), []
    s = new_game(seed=seed)
    while len(out) < n and not s.round_over:
        out.append(s)
        s = step(s, rng.choice(legal_actions(s)))
    return out


def test_fast_net_matches_torch():
    net = _net()
    sts = _states(12)
    idx = [np.array([action_to_index(a) for a in legal_actions(s)]) for s in sts]
    a, b = TorchEvaluator(net).eval_batch(sts, idx), FastNet(net).eval_batch(sts, idx)
    for (pa, va), (pb, vb) in zip(a, b):
        assert np.abs(pa - pb).max() < 1e-5 and abs(va - vb) < 1e-5 and abs(pb.sum() - 1) < 1e-5


def test_fast_net_batching_does_not_change_answers():
    net = _net(1); fast = FastNet(net)
    sts = _states(10, seed=3)
    idx = [np.array([action_to_index(a) for a in legal_actions(s)]) for s in sts]
    whole = fast.eval_batch(sts, idx)
    for i in range(len(sts)):
        p, v = fast.eval_batch([sts[i]], [idx[i]])[0]
        assert np.abs(p - whole[i][0]).max() < 1e-5 and abs(v - whole[i][1]) < 1e-5


def test_search_with_fast_net_agrees_with_torch_search():
    net = _net(2)
    close = 0
    sts = _states(8, seed=5)[2:]
    for s in sts:
        pt = HonestMCTSSearch(net, 40, 2, temperature=1.0, seed=4).search(s, add_noise=False)
        pf = HonestMCTSSearch(net, 40, 2, temperature=1.0, seed=4, evaluator=FastNet(net)).search(s, add_noise=False)
        close += np.abs(pt - pf).sum() < 0.2           # tiny float differences may flip a near-tie
    assert close >= len(sts) - 1


def test_lockstep_self_play_is_valid_and_independent_of_batch_size():
    net = _net(3); fast = FastNet(net)
    w = SelfPlayWorker(net, num_simulations=8, num_determinizations=2, value_mode='mix', evaluator=fast)
    solo = [w.generate_games([sd], batch=1)[0] for sd in (11, 12, 13)]
    together = w.generate_games([11, 12, 13], batch=3)
    for a, b in zip(solo, together):
        assert abs(len(a) - len(b)) <= 2
        for state, policy, value, mask in b:
            assert abs(policy.sum() - 1) < 1e-4 and not (policy[~mask] > 0).any() and abs(value) <= 1
    assert sum(len(a) == len(b) for a, b in zip(solo, together)) >= 2


def test_net_from_state_infers_size_and_fastnet_matches():
    from neural.network import net_from_state
    torch.manual_seed(5)
    big = Red7Net(hidden=64, num_blocks=3).eval()
    net = net_from_state(big.state_dict())
    assert net.res_blocks.__len__() == 3 and net.input_block[0].out_features == 64
    sts = _states(6, seed=9)
    idx = [np.array([action_to_index(a) for a in legal_actions(s)]) for s in sts]
    for (pa, va), (pb, vb) in zip(TorchEvaluator(net).eval_batch(sts, idx), FastNet(net).eval_batch(sts, idx)):
        assert np.abs(pa - pb).max() < 1e-5 and abs(va - vb) < 1e-5
